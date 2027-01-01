# chat.py — LingJie-Chat v1.1 Flash 本地推理：文本做题 + 图像识别
import argparse
import os
import shlex
import time

import numpy as np
import torch
from PIL import Image

from config import (TOKENIZER_PATH, PRETRAIN_CKPT, SFT_CKPT, VISION_CKPT, VLM_CKPT,
                    IMAGE_TOKEN, DIM, VISION_TOKENS, LORA_R, LORA_ALPHA,
                    LORA_TARGETS, MAX_SEQ_LEN)
from vocab import Tokenizer, render_chat
from model import MiniMoE, apply_lora
from vision import VisionEncoder, VisionProjector

MAX_HISTORY_TURNS = 2
DEFAULT_IMG_Q = "What is in this image?"


def load_all(device, ckpt_sft=SFT_CKPT, ckpt_vlm=VLM_CKPT, ckpt_vision=VISION_CKPT):
    tk = Tokenizer.load(TOKENIZER_PATH)
    model = MiniMoE(vocab_size=len(tk))
    if not os.path.exists(ckpt_sft):
        # 还没跑 SFT 时退回预训练权重（只能做文本续写，不会按对话作答）
        print(f"[提示] 未找到 {os.path.basename(ckpt_sft)}，使用预训练权重 {os.path.basename(PRETRAIN_CKPT)}（未做 SFT，回复质量有限）")
        ckpt_sft = PRETRAIN_CKPT
    ck = torch.load(ckpt_sft, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    has_vlm = os.path.exists(ckpt_vlm) and os.path.exists(ckpt_vision)
    vision = projector = None
    if has_vlm:
        model = apply_lora(model, r=LORA_R, alpha=LORA_ALPHA, dropout=0.0,
                           targets=LORA_TARGETS)
        vlm = torch.load(ckpt_vlm, map_location="cpu", weights_only=False)
        model.load_state_dict(vlm["lora"], strict=False)
        projector = VisionProjector(out_dim=DIM, n_tokens=VISION_TOKENS)
        projector.load_state_dict(vlm["projector"])
        vck = torch.load(ckpt_vision, map_location="cpu", weights_only=False)
        vision = VisionEncoder(num_classes=len(vck.get("classes", list(range(100)))))
        vision.load_state_dict(vck["model"])
        vision.eval()
        projector.eval()
    model.eval()
    model = model.to(device)
    if has_vlm:
        vision = vision.to(device)
        projector = projector.to(device)
    return tk, model, projector, vision


def preprocess_image(path, vck=None):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    side = min(w, h)
    l, t = (w - side) // 2, (h - side) // 2
    im = im.crop((l, t, l + side, t + side)).resize((32, 32), Image.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    mean = np.array(vck.get("mean", [0.5071, 0.4867, 0.4408]), dtype=np.float32) if vck else np.array([0.5071, 0.4867, 0.4408], dtype=np.float32)
    std = np.array(vck.get("std", [0.2675, 0.2565, 0.2761]), dtype=np.float32) if vck else np.array([0.2675, 0.2565, 0.2761], dtype=np.float32)
    arr = (arr - mean) / std
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))[None]


@torch.no_grad()
def generate_reply(tk, model, projector, vision, messages, image_tensor, device,
                   max_new_tokens=256, temperature=0.0):
    ids = render_chat(tk, messages, add_generation_prompt=True, add_eos=False)
    if len(ids) > MAX_SEQ_LEN:
        ids = [ids[0]] + ids[-MAX_SEQ_LEN + 1:]
    x = torch.tensor([ids], dtype=torch.long, device=device)
    embeds = model.embed(x)
    if image_tensor is not None:
        if projector is None or vision is None:
            raise RuntimeError("未加载视觉权重（vlm.pt / vision.pt 缺失）")
        _, _, fmap = vision(image_tensor.to(device))
        vis = projector(fmap)
        pos = (x[0] == tk.image_id).nonzero(as_tuple=False).flatten()
        n = vis.size(1)
        if len(pos) < n:
            raise RuntimeError("提示里缺少图像占位 token")
        pos = pos[-n:]
        embeds[0, pos] = vis[0].to(embeds.dtype)
    gen = model.generate_from_embeds(
        embeds, max_new_tokens=max_new_tokens, temperature=temperature,
        top_k=20 if temperature > 0 else None,
        eos_ids=[tk.im_end_id, tk.eos_id])
    return tk.decode(gen[0].tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true", help="强制 CPU 推理")
    ap.add_argument("--temp", type=float, default=0.0, help="采样温度（0=贪心）")
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    print(f"Device: {device}")
    print("Loading tokenizer / model / vision ...")
    tk, model, projector, vision = load_all(device)
    vck = None
    if vision is not None:
        vck = torch.load(VISION_CKPT, map_location="cpu", weights_only=False)
    print("Ready. 命令: /image <图片路径> [问题] | /reset | quit")
    print("示例: You: /image photo.jpg what is this?")
    print("-" * 60)

    history = []
    while True:
        try:
            user = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user:
            continue
        if user.lower() in ("quit", "exit"):
            break
        if user == "/reset":
            history = []
            print("[history cleared]")
            continue

        image_tensor = None
        # 也支持直接粘贴图片路径（自动当作 /image <路径>）
        stripped = user.strip("\"'")
        if not user.startswith("/") and os.path.splitext(stripped)[1].lower() in (
                ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif") and os.path.exists(stripped):
            user = "/image " + user.strip()
        if user.startswith("/image"):
            try:
                parts = shlex.split(user[len("/image"):].strip())
            except ValueError:
                parts = user[len("/image"):].strip().split()
            if not parts:
                print("用法: /image <图片路径> [问题]")
                continue
            img_path = parts[0]
            question = " ".join(parts[1:]).strip() or DEFAULT_IMG_Q
            if not os.path.exists(img_path):
                print(f"[错误] 找不到图片: {img_path}")
                continue
            image_tensor = preprocess_image(img_path, vck)
            content = (IMAGE_TOKEN + " ") * VISION_TOKENS + question
            history_content = f"[image] {question}"
        else:
            content = user
            history_content = user

        messages = []
        for msg in history[-MAX_HISTORY_TURNS * 2:]:
            messages.append(msg)
        messages.append({"role": "user", "content": content})

        t0 = time.time()
        reply = generate_reply(tk, model, projector, vision, messages,
                               image_tensor, device, temperature=args.temp)
        dt = time.time() - t0
        if args.debug:
            print(f"[DEBUG] {reply!r} ({dt:.2f}s)")
        print(f"AI : {reply}")

        history.append({"role": "user", "content": history_content})
        history.append({"role": "assistant", "content": reply})
        if len(history) > MAX_HISTORY_TURNS * 2:
            history = history[-MAX_HISTORY_TURNS * 2:]


if __name__ == "__main__":
    main()
