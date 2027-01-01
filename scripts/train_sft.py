#!/usr/bin/env python3
"""LoRA SFT：在预训练权重上微调对话 / 做题能力，训练结束后合并 LoRA 保存 sft.pt。"""
import argparse
import copy
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from config import (DATA_DIR, CKPT_DIR, LOG_DIR, TOKENIZER_PATH, PRETRAIN_CKPT,
                    SFT_CKPT, MAX_SEQ_LEN, SFT_EPOCHS, SFT_BATCH, SFT_LR,
                    LORA_R, LORA_ALPHA, LORA_DROPOUT, LORA_TARGETS, GRAD_CLIP)
from model import MiniMoE, apply_lora, merged_state_dict, count_params
from vocab import Tokenizer, render_chat

SFT_TRAIN_PATH = os.path.join(DATA_DIR, "sft_train.jsonl")
SFT_VAL_PATH = os.path.join(DATA_DIR, "sft_val.jsonl")


def load_tokenized(path, tk, max_len=MAX_SEQ_LEN):
    samples = []
    skipped = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            ids, mask = render_chat(tk, obj["messages"], add_generation_prompt=False,
                                    add_eos=True, loss_mask=True)
            if len(ids) > max_len or sum(mask) < 2:
                skipped += 1
                continue
            x = np.asarray(ids[:-1], dtype=np.int32)
            y = np.asarray(ids[1:], dtype=np.int32)
            m = np.asarray(mask[1:], dtype=np.uint8)
            samples.append((x, y, m))
    print(f"loaded {path}: {len(samples)} samples (skipped {skipped})", flush=True)
    return samples


def collate(batch, pad_id=0):
    maxlen = max(len(x) for x, _, _ in batch)
    B = len(batch)
    x = np.full((B, maxlen), pad_id, dtype=np.int64)
    y = np.full((B, maxlen), pad_id, dtype=np.int64)
    m = np.zeros((B, maxlen), dtype=np.float32)
    for i, (xi, yi, mi) in enumerate(batch):
        L = len(xi)
        x[i, :L] = xi
        y[i, :L] = yi
        m[i, :L] = mi
    return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(m)


@torch.no_grad()
def eval_loss(model, samples, device, batch_size=32, max_batches=40):
    model.eval()
    total, cnt = 0.0, 0
    for i in range(0, min(len(samples), batch_size * max_batches), batch_size):
        xb, yb, mb = collate(samples[i:i + batch_size])
        xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            _, loss = model(xb, yb, loss_mask=mb)
        total += float(loss) * len(xb)
        cnt += len(xb)
    model.train()
    return total / max(cnt, 1)


def get_lr(step, total_steps, lr, warmup):
    min_lr = lr * 0.1
    if step < warmup:
        return lr * (step + 1) / warmup
    if step >= total_steps:
        return min_lr
    ratio = (step - warmup) / max(1, total_steps - warmup)
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * ratio))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=SFT_EPOCHS)
    ap.add_argument("--batch", type=int, default=SFT_BATCH)
    ap.add_argument("--lr", type=float, default=SFT_LR)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--init", default=PRETRAIN_CKPT)
    ap.add_argument("--train-file", default=SFT_TRAIN_PATH)
    ap.add_argument("--val-file", default=SFT_VAL_PATH)
    ap.add_argument("--out", default=SFT_CKPT)
    args = ap.parse_args()

    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    print(f"device: {device}", flush=True)

    tk = Tokenizer.load(TOKENIZER_PATH)
    model = MiniMoE(vocab_size=len(tk))
    ck = torch.load(args.init, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    print(f"loaded base {args.init} (step {ck.get('step')}, val {ck.get('val_loss')})", flush=True)

    model = apply_lora(model, r=LORA_R, alpha=LORA_ALPHA, dropout=LORA_DROPOUT,
                       targets=LORA_TARGETS)
    model = model.to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable (LoRA): {sum(p.numel() for p in trainable)/1e6:.2f}M / "
          f"total {count_params(model)/1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)

    train_samples = load_tokenized(args.train_file, tk)
    val_samples = load_tokenized(args.val_file, tk) if os.path.exists(args.val_file) else train_samples[:200]

    # 按长度分桶组 batch，减少 padding 浪费（每个 epoch 相同桶，只打乱桶顺序）
    ordered = sorted(range(len(train_samples)), key=lambda i: len(train_samples[i][0]))
    all_batches, cur, cur_tokens = [], [], 0
    token_budget = 6144
    for i in ordered:
        L = len(train_samples[i][0])
        if cur and (cur_tokens + L > token_budget or len(cur) >= 48):
            all_batches.append(cur)
            cur, cur_tokens = [], 0
        cur.append(i)
        cur_tokens += L
    if cur:
        all_batches.append(cur)
    est_steps = max(1, len(all_batches))
    total_steps = est_steps * args.epochs
    print(f"epochs {args.epochs}, batch {args.batch}, buckets/epoch {est_steps}, "
          f"total steps {total_steps}", flush=True)

    rng = random.Random(args.seed)
    metrics_path = os.path.join(LOG_DIR, "sft_metrics.jsonl")
    best_val = float("inf")
    step = 0
    t0 = time.time()
    model.train()

    for epoch in range(args.epochs):
        batches = list(all_batches)
        rng.shuffle(batches)
        print(f"epoch {epoch+1}: {len(batches)} batches", flush=True)

        for batch_ids in batches:
            batch = [train_samples[i] for i in batch_ids]
            xb, yb, mb = collate(batch)
            xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)
            lr = get_lr(step, total_steps, args.lr, args.warmup)
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                _, loss = model(xb, yb, loss_mask=mb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, GRAD_CLIP)
            opt.step()
            step += 1

            if step % args.log_every == 0 or step == 1:
                dt = time.time() - t0
                print(f"ep {epoch+1} step {step}/{total_steps} | loss {float(loss):.4f} | "
                      f"lr {lr:.2e} | {step/dt:.1f} steps/s | {dt/60:.1f} min", flush=True)
                with open(metrics_path, "a") as f:
                    f.write(json.dumps({"step": step, "epoch": epoch + 1,
                                        "loss": float(loss), "lr": lr}) + "\n")

            if step % args.eval_every == 0 or step == total_steps:
                val = eval_loss(model, val_samples, device)
                print(f"  [eval] step {step} val_loss {val:.4f}", flush=True)
                with open(metrics_path, "a") as f:
                    f.write(json.dumps({"step": step, "val_loss": val}) + "\n")
                if val < best_val:
                    best_val = val
                    torch.save({
                        "model": merged_state_dict(model),
                        "step": step,
                        "epoch": epoch + 1,
                        "val_loss": val,
                        "vocab_size": len(tk),
                        "max_seq_len": MAX_SEQ_LEN,
                        "arch": "MiniMoE-v2",
                        "stage": "sft",
                    }, args.out)
                    print(f"  [save] best sft -> {args.out} (val {val:.4f})", flush=True)
        # 每个 epoch 结束额外存一次 last
        torch.save({
            "model": merged_state_dict(model),
            "step": step,
            "epoch": epoch + 1,
            "val_loss": best_val,
            "vocab_size": len(tk),
            "max_seq_len": MAX_SEQ_LEN,
            "arch": "MiniMoE-v2",
            "stage": "sft_last",
        }, os.path.splitext(args.out)[0] + "_last.pt")

    print(f"SFT DONE in {(time.time()-t0)/60:.1f} min, best val {best_val:.4f}", flush=True)


if __name__ == "__main__":
    main()
