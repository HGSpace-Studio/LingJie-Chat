#!/usr/bin/env python3
"""训练 byte-level BPE tokenizer（16k 词表）并保存到 checkpoints/tokenizer.json。"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pyarrow.parquet as pq

from config import RAW_DIR, CKPT_DIR, TOKENIZER_PATH, VOCAB_SIZE
from vocab import train_bpe, Tokenizer


def iter_parquet_text(path, column="text", char_budget=10_000_000, batch_size=2048):
    pf = pq.ParquetFile(path)
    used = 0
    for batch in pf.iter_batches(batch_size=batch_size, columns=[column]):
        texts = batch.column(column).to_pylist()
        for t in texts:
            if not t:
                continue
            yield t
            used += len(t)
            if used >= char_budget:
                return


def iter_json_texts(path, field="text", char_budget=10_000_000):
    used = 0
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    for row in data:
        t = row.get(field)
        if not isinstance(t, str) or not t:
            continue
        yield t
        used += len(t)
        if used >= char_budget:
            return


def main():
    os.makedirs(CKPT_DIR, exist_ok=True)
    t0 = time.time()
    parts = []
    plans = [
        ("tinystories", lambda: iter_parquet_text(os.path.join(RAW_DIR, "TinyStories_train0.parquet"), "text", 220_000_000)),
        ("fineweb_edu", lambda: iter_parquet_text(os.path.join(RAW_DIR, "fineweb_edu_10BT_000.parquet"), "text", 220_000_000)),
        ("openwebmath", lambda: iter_parquet_text(os.path.join(RAW_DIR, "openwebmath_0.parquet"), "text", 30_000_000)),
        ("alpaca", lambda: iter_text_field(os.path.join(RAW_DIR, "alpaca_cleaned.json"), ["instruction", "input", "output"], 15_000_000)),
        ("smoltalk", lambda: iter_chat(os.path.join(RAW_DIR, "smoltalk_train0.parquet"), 25_000_000)),
    ]

    def chained():
        for name, fn in plans:
            n = 0
            for t in fn():
                n += len(t)
                yield t
            print(f"  tokenizer corpus [{name}]: {n/1e6:.1f} M chars", flush=True)

    tok = train_bpe(chained(), vocab_size=VOCAB_SIZE, save_path=TOKENIZER_PATH)
    tk = Tokenizer.load(TOKENIZER_PATH)
    print(f"vocab size: {len(tk)}  time: {time.time()-t0:.0f}s")
    for s in ["What is 347 + 289?", "The answer is 636.", "这张图片是什么？", "Hello, how are you?"]:
        ids = tk.encode(s)
        print(f"  {s!r} -> {len(ids)} tokens -> {tk.decode(ids)!r}")


def iter_text_field(path, fields, char_budget):
    used = 0
    data = json.load(open(path, "r", encoding="utf-8"))
    for row in data:
        t = "\n".join(str(row.get(k) or "") for k in fields).strip()
        if not t:
            continue
        yield t
        used += len(t)
        if used >= char_budget:
            return


def iter_chat(path, char_budget):
    pf = pq.ParquetFile(path)
    used = 0
    for batch in pf.iter_batches(batch_size=1024, columns=["messages"]):
        for msgs in batch.column("messages").to_pylist():
            t = "\n".join(m.get("content", "") for m in msgs if isinstance(m, dict))
            if not t:
                continue
            yield t
            used += len(t)
            if used >= char_budget:
                return


if __name__ == "__main__":
    main()
