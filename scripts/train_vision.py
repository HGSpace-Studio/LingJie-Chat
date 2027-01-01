#!/usr/bin/env python3
"""从零训练 CIFAR-100 视觉编码器（ResNet-18 风格，32x32），保存 checkpoints/vision.pt。"""
import argparse
import io
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from config import (RAW_DIR, CKPT_DIR, LOG_DIR, VISION_CKPT, IMG_CLASSES,
                    VISION_EPOCHS, VISION_BATCH, VISION_LR)
from vision import VisionEncoder

CLASSES = [
    "apple", "aquarium_fish", "baby", "bear", "beaver", "bed", "bee", "beetle",
    "bicycle", "bottle", "bowl", "boy", "bridge", "bus", "butterfly", "camel",
    "can", "castle", "caterpillar", "cattle", "chair", "chimpanzee", "clock",
    "cloud", "cockroach", "couch", "crab", "crocodile", "cup", "dinosaur",
    "dolphin", "elephant", "flatfish", "forest", "fox", "girl", "hamster",
    "house", "kangaroo", "keyboard", "lamp", "lawn_mower", "leopard", "lion",
    "lizard", "lobster", "man", "maple_tree", "motorcycle", "mountain", "mouse",
    "mushroom", "oak_tree", "orange", "orchid", "otter", "palm_tree", "pear",
    "pickup_truck", "pine_tree", "plain", "plate", "poppy", "porcupine",
    "possum", "rabbit", "raccoon", "ray", "road", "rocket", "rose", "sea",
    "seal", "shark", "shrew", "skunk", "skyscraper", "snail", "snake", "spider",
    "squirrel", "streetcar", "sunflower", "sweet_pepper", "table", "tank",
    "telephone", "television", "tiger", "tractor", "train", "trout", "tulip",
    "turtle", "wardrobe", "whale", "willow_tree", "wolf", "woman", "worm",
]
assert len(CLASSES) == 100

MEAN = np.array([0.5071, 0.4867, 0.4408], dtype=np.float32)
STD = np.array([0.2675, 0.2565, 0.2761], dtype=np.float32)
PAD = 4


def load_cifar(path):
    table = pq.read_table(path)
    img_rows = table.column("img").to_pylist()
    labels = table.column("fine_label").to_pylist()
    images = []
    for r in img_rows:
        images.append(r["bytes"] if isinstance(r, dict) else r)
    return images, labels


def decode_image(img_bytes):
    return Image.open(io.BytesIO(img_bytes)).convert("RGB")


def to_tensor(im, train=False, rng=None):
    """rng: python random.Random 风格对象（randint/random）"""
    if train:
        arr = np.asarray(im, dtype=np.uint8)
        if arr.shape[0] != 32 or arr.shape[1] != 32:
            im = im.resize((32, 32), Image.BILINEAR)
            arr = np.asarray(im, dtype=np.uint8)
        arr = np.pad(arr, ((PAD, PAD), (PAD, PAD), (0, 0)), mode="reflect")
        x = rng.randint(0, 2 * PAD)
        y = rng.randint(0, 2 * PAD)
        arr = arr[y:y + 32, x:x + 32]
        if rng.random() < 0.5:
            arr = arr[:, ::-1]
    else:
        if im.size != (32, 32):
            im = im.resize((32, 32), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.uint8)
    arr = (arr.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


class CIFAR100Dataset(Dataset):
    def __init__(self, images, labels, train=False):
        self.images = images
        self.labels = labels
        self.train = train

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        im = decode_image(self.images[idx])
        x = to_tensor(im, train=self.train, rng=self.rng)
        return x, self.labels[idx]

    def __getstate__(self):
        return {"images": self.images, "labels": self.labels, "train": self.train}

    def __setstate__(self, state):
        self.__dict__.update(state)

    @property
    def rng(self):
        import random as _random
        return _random


def get_lr(epoch, total_epochs, lr, warmup=2):
    if epoch < warmup:
        return lr * (epoch + 1) / warmup
    ratio = (epoch - warmup) / max(1, total_epochs - warmup)
    return 0.5 * lr * (1 + math.cos(math.pi * ratio)) + 1e-4


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            logits, _, _ = model(xb)
        pred = logits.float().argmax(dim=-1)
        correct += (pred == yb).sum().item()
        total += yb.size(0)
    model.train()
    return correct / max(total, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=VISION_EPOCHS)
    ap.add_argument("--batch", type=int, default=VISION_BATCH)
    ap.add_argument("--lr", type=float, default=VISION_LR)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--time-budget-min", type=float, default=34.0)
    args = ap.parse_args()

    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    print(f"device: {device}", flush=True)

    tr_imgs, tr_labels = load_cifar(os.path.join(RAW_DIR, "cifar100_train.parquet"))
    te_imgs, te_labels = load_cifar(os.path.join(RAW_DIR, "cifar100_test.parquet"))
    print(f"train {len(tr_labels)}, test {len(te_labels)}", flush=True)

    train_ds = CIFAR100Dataset(tr_imgs, tr_labels, train=True)
    test_ds = CIFAR100Dataset(te_imgs, te_labels, train=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=args.workers, drop_last=True,
                              persistent_workers=args.workers > 0)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=2)

    model = VisionEncoder(num_classes=IMG_CLASSES).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    print(f"vision encoder params: {nparams/1e6:.2f}M", flush=True)

    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9,
                          weight_decay=5e-4, nesterov=True)
    metrics_path = os.path.join(LOG_DIR, "vision_metrics.jsonl")
    best_acc = 0.0
    t0 = time.time()

    for epoch in range(args.epochs):
        lr = get_lr(epoch, args.epochs, args.lr)
        for g in opt.param_groups:
            g["lr"] = lr
        model.train()
        run_loss, seen, correct = 0.0, 0, 0
        te = time.time()
        for xb, yb in train_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                logits, _, _ = model(xb)
                loss = F.cross_entropy(logits.float(), yb, label_smoothing=0.1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            run_loss += float(loss) * xb.size(0)
            seen += xb.size(0)
            correct += (logits.detach().float().argmax(-1) == yb).sum().item()

        if epoch % 2 == 1 or epoch == args.epochs - 1:
            test_acc = evaluate(model, test_loader, device)
            print(f"epoch {epoch+1}/{args.epochs} | lr {lr:.3f} | train_loss {run_loss/seen:.3f} | "
                  f"train_acc {correct/seen:.3f} | TEST top1 {test_acc:.4f} | {time.time()-te:.0f}s/epoch",
                  flush=True)
            with open(metrics_path, "a") as f:
                f.write(json.dumps({"epoch": epoch + 1, "lr": lr, "loss": run_loss / seen,
                                    "train_acc": correct / seen, "test_acc": test_acc}) + "\n")
            if test_acc > best_acc:
                best_acc = test_acc
                torch.save({
                    "model": model.state_dict(),
                    "classes": CLASSES,
                    "img_size": 32,
                    "mean": [float(x) for x in MEAN],
                    "std": [float(x) for x in STD],
                    "test_acc": test_acc,
                    "epoch": epoch + 1,
                }, VISION_CKPT)
                print(f"  [save] best vision -> {VISION_CKPT} (test {test_acc:.4f})", flush=True)
        else:
            print(f"epoch {epoch+1}/{args.epochs} | lr {lr:.3f} | train_loss {run_loss/seen:.3f} | "
                  f"train_acc {correct/seen:.3f} | {time.time()-te:.0f}s/epoch", flush=True)

        if (time.time() - t0) / 60 > args.time_budget_min:
            print(f"time budget {args.time_budget_min} min reached, stopping early", flush=True)
            break

    print(f"VISION DONE in {(time.time()-t0)/60:.1f} min, best TEST top1 {best_acc:.4f}", flush=True)


if __name__ == "__main__":
    main()
