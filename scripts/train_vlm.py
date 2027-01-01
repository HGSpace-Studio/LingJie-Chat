#!/usr/bin/env python3
"""多模态对齐训练：冻结视觉编码器与 SFT 后的 LLM，只训练视觉投影器 + 新 LoRA。

数据：CIFAR-100 训练图的图像问答（模板化）+ 文本 SFT 样本（防止遗忘）。
保存 checkpoints/vlm.pt（LoRA + projector）。
"""
import argparse
import json
import math
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np
import torch
import torch.nn.functional as F

from config import (RAW_DIR, CKPT_DIR, LOG_DIR, TOKENIZER_PATH, SFT_CKPT,
                    VISION_CKPT, VLM_CKPT, MAX_SEQ_LEN, IMAGE_TOKEN, DIM,
                    LORA_R, LORA_ALPHA, LORA_DROPOUT, LORA_TARGETS,
                    VLM_EPOCHS, VLM_LR, VLM_PROJ_LR, VLM_TEXT_RATIO, VISION_TOKENS)
from model import MiniMoE, apply_lora, count_params
from vision import VisionEncoder, VisionProjector
from vocab import Tokenizer, render_chat
from train_vision import load_cifar, decode_image, to_tensor, CLASSES, CIFAR100Dataset
from prepare_sft import SFT_TRAIN_PATH

QUESTIONS = [
    "What is in this image?",
    "What is shown in the picture?",
    "Identify the object in the image.",
    "What animal or object is in this picture?",
    "What is this?",
    "Name the category of this image.",
    "Look at the image. What do you see?",
    "Can you tell me what is in the picture?",
    "What is the main object in this image?",
    "Which category does this picture belong to?",
    "Describe what you see in the image.",
    "Tell me what is in this image.",
    "What is the object shown here?",
    "Look closely at the picture. What is it?",
    "What do you recognize in this picture?",
]
ANSWERS = [
    "This is {art} {name}.",
    "It is {art} {name}.",
    "The image shows {art} {name}.",
    "I see {art} {name} in the image.",
    "That is {art} {name}.",
    "It looks like {art} {name}.",
    "This picture shows {art} {name}.",
    "I can see {art} {name}.",
]


def article(name):
    return "an" if name[0].lower() in "aeiou" else "a"


def display_name(label_idx):
    return CLASSES[label_idx].replace("_", " ")


def build_vision_prompt_answer(tk, label_idx, rng):
    name = display_name(label_idx)
    q = rng.choice(QUESTIONS)
    a = rng.choice(ANSWERS).format(art=article(name), name=name)
    content = f"{IMAGE_TOKEN} {IMAGE_TOKEN} {IMAGE_TOKEN} {IMAGE_TOKEN} {q}"
    msgs = [{"role": "user", "content": content},
            {"role": "assistant", "content": a}]
    ids, mask = render_chat(tk, msgs, add_generation_prompt=False,
                            add_eos=True, loss_mask=True)
    return ids, mask, a


def build_text_prompt_answer(tk, messages):
    ids, mask = render_chat(tk, messages, add_generation_prompt=False,
                            add_eos=True, loss_mask=True)
    return ids, mask


def load_text_sft(tk, path, max_len=MAX_SEQ_LEN, stride=4):
    """stride 抽样文本 SFT 子集（约 1/4），用于防止遗忘。"""
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i % stride != 0:
                continue
            obj = json.loads(line)
            ids, mask = build_text_prompt_answer(tk, obj["messages"])
            if len(ids) <= max_len and sum(mask) >= 2:
                samples.append((ids, mask))
    print(f"text sft samples: {len(samples)}", flush=True)
    return samples


def collate(records, pad_id):
    """records: list of dict(ids, mask, image=None|tensor(3,32,32))"""
    maxlen = max(len(r["ids"]) - 1 for r in records)
    B = len(records)
    x = np.full((B, maxlen), pad_id, dtype=np.int64)
    y = np.full((B, maxlen), pad_id, dtype=np.int64)
    m = np.zeros((B, maxlen), dtype=np.float32)
    images, img_rows = [], []
    for i, r in enumerate(records):
        ids, mask = r["ids"], r["mask"]
        L = len(ids) - 1
        x[i, :L] = ids[:-1]
        y[i, :L] = ids[1:]
        m[i, :L] = mask[1:]
        if r.get("image") is not None:
            images.append(r["image"])
            img_rows.append(i)
    out = {
        "x": torch.from_numpy(x),
        "y": torch.from_numpy(y),
        "m": torch.from_numpy(m),
        "images": torch.stack(images) if images else None,
        "img_rows": torch.tensor(img_rows, dtype=torch.long),
    }
    return out


def mix_embeds(model, projector, xb, fmap):
    """xb: (B,T) ids；fmap: (N_vis, 512, 4, 4) 对应 xb 中的视觉样本行。"""
    embeds = model.embed(xb)  # (B,T,D)
    if fmap is not None and fmap.size(0) > 0:
        vis = projector(fmap).to(embeds.dtype)  # (N_vis, n_tokens, D)
        xb_cpu = xb
        n_tok = vis.size(1)
        for j in range(vis.size(0)):
            row = j  # 视觉样本放在 batch 前部
            pos = (xb_cpu[row] == model.image_token_id).nonzero(as_tuple=False).flatten()
            if len(pos) != n_tok:
                continue
            embeds[row, pos] = vis[j]
    return embeds


@torch.no_grad()
def evaluate_vision(model, projector, encoder, test_imgs, test_labels, idxs,
                    tk, device, batch_size=100, max_new_tokens=18):
    model.eval()
    correct = 0
    total = 0
    for s in range(0, len(idxs), batch_size):
        chunk = idxs[s:s + batch_size]
        imgs = torch.stack([to_tensor(decode_image(test_imgs[i]), train=False) for i in chunk]).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            _, _, fmap = encoder(imgs)
        # 视觉问答提示（固定模板之一）
        records = []
        for i in chunk:
            content = f"{IMAGE_TOKEN} {IMAGE_TOKEN} {IMAGE_TOKEN} {IMAGE_TOKEN} What is in this image?"
            ids = render_chat(tk, [{"role": "user", "content": content}],
                              add_generation_prompt=True, add_eos=False)
            records.append({"ids": ids + [0], "mask": [0] * (len(ids) + 1), "image": None})
        ct = collate(records, tk.pad_id)
        xb = ct["x"].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            embeds = mix_embeds(model, projector, xb, fmap)
        gen = model.generate_from_embeds(embeds, max_new_tokens=max_new_tokens,
                                         temperature=0.0,
                                         eos_ids=[tk.im_end_id, tk.eos_id])
        for k, i in enumerate(chunk):
            reply = tk.decode(gen[k].tolist()).lower()
            gold = display_name(test_labels[i])
            total += 1
            if gold in reply:
                correct += 1
    model.train()
    return correct / max(total, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=VLM_EPOCHS)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=VLM_LR)
    ap.add_argument("--proj-lr", type=float, default=VLM_PROJ_LR)
    ap.add_argument("--text-ratio", type=float, default=VLM_TEXT_RATIO)
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-images", type=int, default=500)
    ap.add_argument("--steps-limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    print(f"device: {device}", flush=True)

    tk = Tokenizer.load(TOKENIZER_PATH)
    model = MiniMoE(vocab_size=len(tk))
    ck = torch.load(SFT_CKPT, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    print(f"loaded sft {SFT_CKPT} (step {ck.get('step')}, val {ck.get('val_loss')})", flush=True)

    model = apply_lora(model, r=LORA_R, alpha=LORA_ALPHA, dropout=LORA_DROPOUT,
                       targets=LORA_TARGETS)
    model.image_token_id = tk.image_id
    model = model.to(device)

    vck = torch.load(VISION_CKPT, map_location="cpu", weights_only=False)
    encoder = VisionEncoder(num_classes=len(CLASSES)).to(device)
    encoder.load_state_dict(vck["model"])
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False
    print(f"loaded vision {VISION_CKPT} (test_acc {vck.get('test_acc')})", flush=True)

    projector = VisionProjector(out_dim=DIM, n_tokens=VISION_TOKENS).to(device)

    lora_params = [p for p in model.parameters() if p.requires_grad]
    proj_params = list(projector.parameters())
    print(f"trainable: lora {sum(p.numel() for p in lora_params)/1e6:.2f}M, "
          f"projector {sum(p.numel() for p in proj_params)/1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": args.lr, "initial_lr": args.lr, "weight_decay": 0.01},
        {"params": proj_params, "lr": args.proj_lr, "initial_lr": args.proj_lr, "weight_decay": 0.0},
    ], betas=(0.9, 0.95))

    tr_imgs, tr_labels = load_cifar(os.path.join(RAW_DIR, "cifar100_train.parquet"))
    te_imgs, te_labels = load_cifar(os.path.join(RAW_DIR, "cifar100_test.parquet"))
    text_samples = load_text_sft(tk, SFT_TRAIN_PATH)
    print(f"cifar train {len(tr_labels)}, test {len(te_labels)}", flush=True)

    eval_idxs = list(range(0, min(args.eval_images, len(te_labels))))
    n_vis_per_batch = max(1, int(round(args.batch * (1 - args.text_ratio))))
    n_txt_per_batch = max(0, args.batch - n_vis_per_batch)
    vis_per_epoch = len(tr_labels)
    steps_per_epoch = max(1, vis_per_epoch // n_vis_per_batch)
    total_steps = steps_per_epoch * args.epochs
    if args.steps_limit > 0:
        total_steps = min(total_steps, args.steps_limit)
    print(f"steps/epoch {steps_per_epoch}, total steps {total_steps} "
          f"(vision {n_vis_per_batch} + text {n_txt_per_batch})/batch", flush=True)

    def lr_mult(step):
        if step < 50:
            return (step + 1) / 50
        if step >= total_steps:
            return 0.1
        ratio = (step - 50) / max(1, total_steps - 50)
        return 0.1 + 0.45 * (1 + math.cos(math.pi * ratio))

    metrics_path = os.path.join(LOG_DIR, "vlm_metrics.jsonl")
    best_acc = -1.0
    step = 0
    t0 = time.time()
    model.train()
    projector.train()
    perm = list(range(len(tr_labels)))
    rng.shuffle(perm)
    perm_pos = 0
    rng_text = np.random.default_rng(args.seed)

    while step < total_steps:
        records = []
        # 视觉样本
        vis_rows = []
        for _ in range(n_vis_per_batch):
            if perm_pos >= len(perm):
                rng.shuffle(perm)
                perm_pos = 0
            di = perm[perm_pos]
            perm_pos += 1
            img = to_tensor(decode_image(tr_imgs[di]), train=True, rng=rng)
            ids, mask, _ = build_vision_prompt_answer(tk, tr_labels[di], rng)
            records.append({"ids": ids, "mask": mask, "image": img})
            vis_rows.append(len(records) - 1)
        # 文本样本
        for _ in range(n_txt_per_batch):
            ti = int(rng_text.integers(0, len(text_samples)))
            ids, mask = text_samples[ti]
            records.append({"ids": ids, "mask": mask, "image": None})
        # 视觉样本放在 batch 前部（mix_embeds 依赖行号）
        records = [r for r in records if r["image"] is not None] + \
                  [r for r in records if r["image"] is None]

        ct = collate(records, tk.pad_id)
        xb = ct["x"].to(device)
        yb = ct["y"].to(device)
        mb = ct["m"].to(device)
        imgs = ct["images"].to(device) if ct["images"] is not None else None

        for g in opt.param_groups:
            g["lr"] = g["initial_lr"] * lr_mult(step)

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            if imgs is not None:
                with torch.no_grad():
                    _, _, fmap = encoder(imgs)
                fmap = fmap.detach()
            else:
                fmap = None
            embeds = mix_embeds(model, projector, xb, fmap)
            _, loss = model(inputs_embeds=embeds, targets=yb, loss_mask=mb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lora_params + proj_params, 1.0)
        opt.step()
        step += 1

        if step % args.log_every == 0 or step == 1:
            dt = time.time() - t0
            print(f"step {step}/{total_steps} | loss {float(loss):.4f} | "
                  f"{step/dt:.2f} steps/s | {dt/60:.1f} min", flush=True)
            with open(metrics_path, "a") as f:
                f.write(json.dumps({"step": step, "loss": float(loss), "time": dt}) + "\n")

        if step % args.eval_every == 0 or step == total_steps:
            acc = evaluate_vision(model, projector, encoder, te_imgs, te_labels,
                                  eval_idxs, tk, device)
            print(f"  [eval] step {step} vision QA acc {acc:.4f} (n={len(eval_idxs)})", flush=True)
            with open(metrics_path, "a") as f:
                f.write(json.dumps({"step": step, "val_acc": acc}) + "\n")
            if acc > best_acc:
                best_acc = acc
                torch.save({
                    "lora": {k: v.cpu() for k, v in model.state_dict().items() if "lora_" in k},
                    "projector": {k: v.cpu() for k, v in projector.state_dict().items()},
                    "step": step,
                    "val_acc": acc,
                    "vision_tokens": VISION_TOKENS,
                }, VLM_CKPT)
                print(f"  [save] best vlm -> {VLM_CKPT} (acc {acc:.4f})", flush=True)

    print(f"VLM DONE in {(time.time()-t0)/60:.1f} min, best vision QA acc {best_acc:.4f}", flush=True)


if __name__ == "__main__":
    main()
