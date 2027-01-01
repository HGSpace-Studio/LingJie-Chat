#!/usr/bin/env python3
"""预训练 MiniMoE v2：多源混合采样（TinyStories / FineWeb-Edu / OpenWebMath / 合成算术）。"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from config import (PRETRAIN_DIR, CKPT_DIR, LOG_DIR, TOKENIZER_PATH, PRETRAIN_CKPT,
                    MAX_SEQ_LEN, PRETRAIN_STEPS, PRETRAIN_LR, PRETRAIN_MIN_LR,
                    PRETRAIN_WARMUP, PRETRAIN_WEIGHT_DECAY, GRAD_CLIP, VOCAB_SIZE)
from model import MiniMoE, count_params
from vocab import Tokenizer

MIX = {
    "tinystories": 0.30,
    "fineweb": 0.45,
    "openwebmath": 0.10,
    "arith": 0.15,
}


class BinPools:
    def __init__(self, names):
        self.names = names
        self.bins = {}
        for n in names:
            p = os.path.join(PRETRAIN_DIR, f"{n}.bin")
            self.bins[n] = np.memmap(p, dtype=np.uint16, mode="r")
        self.weights = np.array([MIX[n] for n in names], dtype=np.float64)
        self.weights /= self.weights.sum()

    def sample_batch(self, rng, batch_size, seq_len):
        xs = np.empty((batch_size, seq_len), dtype=np.int64)
        ys = np.empty((batch_size, seq_len), dtype=np.int64)
        src_ids = rng.choice(len(self.names), size=batch_size, p=self.weights)
        for i, sid in enumerate(src_ids):
            arr = self.bins[self.names[sid]]
            off = int(rng.integers(0, len(arr) - seq_len - 1))
            xs[i] = arr[off:off + seq_len]
            ys[i] = arr[off + 1:off + 1 + seq_len]
        return xs, ys


def load_val_windows(seq_len):
    windows = []
    for name in ("val_tinystories", "val_fineweb"):
        p = os.path.join(PRETRAIN_DIR, f"{name}.bin")
        if not os.path.exists(p):
            continue
        arr = np.memmap(p, dtype=np.uint16, mode="r")
        step = max((len(arr) - seq_len - 1) // 16, 1)
        for i in range(16):
            off = i * step
            if off + seq_len + 1 > len(arr):
                break
            x = arr[off:off + seq_len].astype(np.int64)
            y = arr[off + 1:off + 1 + seq_len].astype(np.int64)
            windows.append((x, y))
    return windows


@torch.no_grad()
def evaluate(model, val_windows, device):
    model.eval()
    losses = []
    for x, y in val_windows:
        xb = torch.from_numpy(x).unsqueeze(0).to(device)
        yb = torch.from_numpy(y).unsqueeze(0).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            _, loss = model(xb, yb)
        losses.append(float(loss))
    model.train()
    return sum(losses) / max(len(losses), 1)


def get_lr(step, total_steps, lr, min_lr, warmup):
    if step < warmup:
        return lr * (step + 1) / warmup
    if step >= total_steps:
        return min_lr
    ratio = (step - warmup) / max(1, total_steps - warmup)
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * ratio))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=PRETRAIN_STEPS)
    ap.add_argument("--lr", type=float, default=PRETRAIN_LR)
    ap.add_argument("--micro-batch", type=int, default=12)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--resume", default="")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    print(f"device: {device}", flush=True)

    tk = Tokenizer.load(TOKENIZER_PATH)
    model = MiniMoE(vocab_size=len(tk)).to(device)
    n_all = count_params(model)
    n_act = count_params(model)
    print(f"params: {n_all/1e6:.2f}M, vocab: {len(tk)}", flush=True)

    # 参数分组：只对 2D 权重做 weight decay
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if p.ndim >= 2:
            decay.append(p)
        else:
            no_decay.append(p)
    opt = torch.optim.AdamW([
        {"params": decay, "weight_decay": PRETRAIN_WEIGHT_DECAY},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=args.lr, betas=(0.9, 0.95), eps=1e-8)

    start_step = 0
    best_val = float("inf")
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        start_step = ck.get("step", 0)
        best_val = ck.get("val_loss", float("inf"))
        print(f"resumed from {args.resume} at step {start_step}, val {best_val:.4f}", flush=True)

    pools = BinPools(list(MIX.keys()))
    for n in pools.names:
        print(f"  bin {n}: {len(pools.bins[n])/1e6:.1f}M tokens", flush=True)
    val_windows = load_val_windows(MAX_SEQ_LEN)
    print(f"val windows: {len(val_windows)}", flush=True)
    rng = np.random.default_rng(args.seed + 1)

    tokens_per_step = args.micro_batch * args.grad_accum * MAX_SEQ_LEN
    print(f"tokens/step: {tokens_per_step}, total tokens: {tokens_per_step*args.steps/1e6:.1f}M", flush=True)

    metrics_path = os.path.join(LOG_DIR, "pretrain_metrics.jsonl")
    t_start = time.time()
    tokens_done = 0
    model.train()

    for step in range(start_step, args.steps):
        lr = get_lr(step, args.steps, args.lr, PRETRAIN_MIN_LR, PRETRAIN_WARMUP)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(args.grad_accum):
            xs, ys = pools.sample_batch(rng, args.micro_batch, MAX_SEQ_LEN)
            xb = torch.from_numpy(xs).to(device, non_blocking=True)
            yb = torch.from_numpy(ys).to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                _, loss = model(xb, yb)
                loss = loss / args.grad_accum
            loss.backward()
            loss_acc += float(loss.detach())
            tokens_done += args.micro_batch * MAX_SEQ_LEN
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        opt.step()

        step += 1
        if step % args.log_every == 0 or step == 1:
            dt = time.time() - t_start
            tok_s = tokens_done / max(dt, 1e-6)
            print(f"step {step}/{args.steps} | loss {loss_acc:.4f} | lr {lr:.2e} | "
                  f"{tok_s/1000:.1f}k tok/s | {dt/60:.1f} min", flush=True)
            with open(metrics_path, "a") as f:
                f.write(json.dumps({"step": step, "loss": loss_acc, "lr": lr,
                                    "tok_s": tok_s, "time": dt}) + "\n")

        if step % args.eval_every == 0 or step == args.steps:
            val = evaluate(model, val_windows, device)
            print(f"  [eval] step {step} val_loss {val:.4f} ppl {math.exp(min(val, 20)):.1f}", flush=True)
            ck = {
                "model": model.state_dict(),
                "step": step,
                "val_loss": val,
                "vocab_size": len(tk),
                "max_seq_len": MAX_SEQ_LEN,
                "arch": "MiniMoE-v2",
            }
            torch.save(ck, os.path.join(CKPT_DIR, "pretrain_last.pt"))
            if val < best_val:
                best_val = val
                torch.save(ck, PRETRAIN_CKPT)
                print(f"  [save] best checkpoint -> {PRETRAIN_CKPT} (val {val:.4f})", flush=True)
            with open(metrics_path, "a") as f:
                f.write(json.dumps({"step": step, "val_loss": val}) + "\n")

    total_time = time.time() - t_start
    print(f"DONE {args.steps - start_step} steps in {total_time/60:.1f} min, "
          f"{tokens_done/1e6:.1f}M tokens, best val {best_val:.4f}", flush=True)


if __name__ == "__main__":
    main()
