#!/usr/bin/env python3
"""多线程分块下载 Hugging Face 数据集到 data/raw/（支持断点续传）。

用法: python scripts/fetch_data.py [--only name1,name2]
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
HF = "https://huggingface.co/datasets"

FILES = [
    ("TinyStories_train0.parquet", f"{HF}/roneneldan/TinyStories/resolve/main/data/train-00000-of-00004-2d5a1467fff1081b.parquet"),
    ("TinyStories_train1.parquet", f"{HF}/roneneldan/TinyStories/resolve/main/data/train-00001-of-00004-5852b56a2bd28fd9.parquet"),
    ("TinyStories_valid.parquet", f"{HF}/roneneldan/TinyStories/resolve/main/data/validation-00000-of-00001-869c898b519ad725.parquet"),
    ("fineweb_edu_10BT_000.parquet", f"{HF}/HuggingFaceFW/fineweb-edu/resolve/main/sample/10BT/000_00000.parquet"),
    ("openwebmath_0.parquet", f"{HF}/open-web-math/open-web-math/resolve/main/data/train-00000-of-00114-5a023365406cb9c4.parquet"),
    ("gsm8k_train.parquet", f"{HF}/openai/gsm8k/resolve/main/main/train-00000-of-00001.parquet"),
    ("gsm8k_test.parquet", f"{HF}/openai/gsm8k/resolve/main/main/test-00000-of-00001.parquet"),
    ("metamathqa.json", f"{HF}/meta-math/MetaMathQA/resolve/main/MetaMathQA-395K.json"),
    ("orca_math.parquet", f"{HF}/microsoft/orca-math-word-problems-200k/resolve/main/data/train-00000-of-00001.parquet"),
    ("alpaca_cleaned.json", f"{HF}/yahma/alpaca-cleaned/resolve/main/alpaca_data_cleaned.json"),
    ("cifar100_train.parquet", f"{HF}/uoft-cs/cifar100/resolve/main/cifar100/train-00000-of-00001.parquet"),
    ("cifar100_test.parquet", f"{HF}/uoft-cs/cifar100/resolve/main/cifar100/test-00000-of-00001.parquet"),
    ("smoltalk_train0.parquet", f"{HF}/HuggingFaceTB/smoltalk/resolve/main/data/all/train-00000-of-00009.parquet"),
]


def remote_size(url):
    out = subprocess.run(
        ["curl", "-sS", "-I", "-L", "-m", "30", url],
        capture_output=True, text=True).stdout
    size = None
    for line in out.splitlines():
        low = line.lower()
        if low.startswith("content-length:"):
            size = int(line.split(":", 1)[1].strip())
    return size


def fetch_chunk(url, start, end, part):
    expect = end - start + 1
    for attempt in range(8):
        if os.path.exists(part) and os.path.getsize(part) == expect:
            return True
        cmd = ["curl", "-sS", "-L", "--retry", "3", "-m", "900",
               "-r", f"{start}-{end}", "-o", part, url]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if os.path.exists(part) and os.path.getsize(part) == expect:
            return True
        time.sleep(2 + attempt * 2)
    return False


def download(name, url, chunks=8):
    dest = os.path.join(RAW, name)
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"[skip] {name} ({os.path.getsize(dest)/1e6:.1f} MB)", flush=True)
        return True
    size = remote_size(url)
    while size is None:
        print(f"[warn] cannot get size for {name}, retry...", flush=True)
        time.sleep(5)
        size = remote_size(url)
    print(f"[down] {name}: {size/1e6:.1f} MB in {chunks} chunks", flush=True)
    part_dir = os.path.join(RAW, "_parts", name)
    os.makedirs(part_dir, exist_ok=True)
    per = (size + chunks - 1) // chunks
    ranges = []
    for i in range(chunks):
        s = i * per
        e = min(size - 1, s + per - 1)
        if s <= e:
            ranges.append((s, e, os.path.join(part_dir, f"{i:02d}.part")))
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=chunks) as ex:
        ok = list(ex.map(lambda r: fetch_chunk(url, *r), ranges))
    if not all(ok):
        print(f"[FAIL] {name} chunks failed", flush=True)
        return False
    tmp = dest + ".tmp"
    with open(tmp, "wb") as out:
        for _, _, part in ranges:
            with open(part, "rb") as f:
                while True:
                    buf = f.read(1 << 22)
                    if not buf:
                        break
                    out.write(buf)
    os.replace(tmp, dest)
    dt = time.time() - t0
    for _, _, part in ranges:
        try:
            os.remove(part)
        except OSError:
            pass
    try:
        os.rmdir(part_dir)
    except OSError:
        pass
    print(f"[done] {name}: {size/1e6:.1f} MB in {dt:.0f}s ({size/dt/1e6:.1f} MB/s)", flush=True)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--chunks", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(RAW, exist_ok=True)
    only = set(x for x in args.only.split(",") if x)
    fails = []
    for name, url in FILES:
        if only and not any(o in name for o in only):
            continue
        if not download(name, url, chunks=args.chunks):
            fails.append(name)
    if fails:
        print("FAILED:", fails)
        sys.exit(1)
    print("ALL DOWNLOADS DONE")


if __name__ == "__main__":
    main()
