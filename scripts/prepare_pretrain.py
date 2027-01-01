#!/usr/bin/env python3
"""把下载的原始语料 tokenize 成 uint16 二进制文件 data/pretrain/*.bin。

来源：TinyStories、FineWeb-Edu、OpenWebMath、合成算术题；验证集：TinyStories valid + FineWeb-Edu 留出。
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pyarrow.parquet as pq

from config import RAW_DIR, PRETRAIN_DIR, TOKENIZER_PATH
from vocab import Tokenizer
import arith_gen

TARGETS = {
    "tinystories": 55_000_000,
    "fineweb": 85_000_000,
    "openwebmath": 20_000_000,
    "arith": 20_000_000,
}
VAL_TS_TOKENS = 2_500_000
VAL_FWE_TOKENS = 2_000_000


def docs_from_parquet(path, column="text"):
    pf = pq.ParquetFile(path)
    for batch in pf.iter_batches(batch_size=512, columns=[column]):
        for t in batch.column(column).to_pylist():
            if t:
                yield t


def write_stream(out_path, doc_iter, tk, max_tokens, truncate_tokens=None, min_chars=0):
    eos = tk.eos_id
    total = 0
    ndocs = 0
    buf = []

    with open(out_path, "wb") as f:
        def flush():
            nonlocal total, ndocs
            if not buf:
                return False
            encs = tk.backend.encode_batch(buf, add_special_tokens=False)
            for enc in encs:
                ids = enc.ids
                if truncate_tokens and len(ids) > truncate_tokens:
                    ids = ids[:truncate_tokens]
                arr = np.asarray(ids + [eos], dtype=np.uint16)
                f.write(arr.tobytes())
                total += len(ids) + 1
            ndocs += len(encs)
            buf.clear()
            return total >= max_tokens

        for doc in doc_iter:
            if not doc or len(doc) < min_chars:
                continue
            buf.append(doc)
            if len(buf) >= 256:
                if flush():
                    break
        else:
            flush()
        if buf:
            flush()
    return total, ndocs


def main():
    os.makedirs(PRETRAIN_DIR, exist_ok=True)
    tk = Tokenizer.load(TOKENIZER_PATH)
    meta = {"sources": {}, "val": {}}

    # 1) TinyStories
    t0 = time.time()
    p = os.path.join(PRETRAIN_DIR, "tinystories.bin")
    n, d = write_stream(
        p,
        (t for f in ("TinyStories_train0.parquet", "TinyStories_train1.parquet")
         for t in docs_from_parquet(os.path.join(RAW_DIR, f), "text")),
        tk, TARGETS["tinystories"], min_chars=80)
    print(f"tinystories: {n/1e6:.1f}M tokens, {d} docs, {time.time()-t0:.0f}s", flush=True)
    meta["sources"]["tinystories"] = {"tokens": n, "docs": d}

    # 验证集：TinyStories valid
    p = os.path.join(PRETRAIN_DIR, "val_tinystories.bin")
    n, d = write_stream(
        p, docs_from_parquet(os.path.join(RAW_DIR, "TinyStories_valid.parquet"), "text"),
        tk, VAL_TS_TOKENS, min_chars=80)
    print(f"val_tinystories: {n/1e6:.1f}M tokens", flush=True)
    meta["val"]["tinystories"] = {"tokens": n}

    # 2) FineWeb-Edu：先留出验证，再取训练
    t0 = time.time()
    fwe_stream = docs_from_parquet(os.path.join(RAW_DIR, "fineweb_edu_10BT_000.parquet"), "text")
    p_val = os.path.join(PRETRAIN_DIR, "val_fineweb.bin")
    nv, _ = write_stream(p_val, fwe_stream, tk, VAL_FWE_TOKENS, min_chars=300)
    p = os.path.join(PRETRAIN_DIR, "fineweb.bin")
    n, d = write_stream(p, fwe_stream, tk, TARGETS["fineweb"], truncate_tokens=1024, min_chars=300)
    print(f"fineweb: {n/1e6:.1f}M tokens, {d} docs, {time.time()-t0:.0f}s (val {nv/1e6:.1f}M)", flush=True)
    meta["sources"]["fineweb"] = {"tokens": n, "docs": d}
    meta["val"]["fineweb"] = {"tokens": nv}

    # 3) OpenWebMath
    t0 = time.time()
    p = os.path.join(PRETRAIN_DIR, "openwebmath.bin")
    n, d = write_stream(
        p, docs_from_parquet(os.path.join(RAW_DIR, "openwebmath_0.parquet"), "text"),
        tk, TARGETS["openwebmath"], truncate_tokens=1024, min_chars=200)
    print(f"openwebmath: {n/1e6:.1f}M tokens, {d} docs, {time.time()-t0:.0f}s", flush=True)
    meta["sources"]["openwebmath"] = {"tokens": n, "docs": d}

    # 4) 合成算术题
    t0 = time.time()
    import random
    rng = random.Random(1234)
    def arith_docs():
        while True:
            s = arith_gen.random_sample(rng)
            yield arith_gen.pretrain_text(s)
    p = os.path.join(PRETRAIN_DIR, "arith.bin")
    n, d = write_stream(p, arith_docs(), tk, TARGETS["arith"])
    print(f"arith: {n/1e6:.1f}M tokens, {d} docs, {time.time()-t0:.0f}s", flush=True)
    meta["sources"]["arith"] = {"tokens": n, "docs": d}

    with open(os.path.join(PRETRAIN_DIR, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    total = sum(v["tokens"] for v in meta["sources"].values())
    print(f"TOTAL pretrain tokens: {total/1e6:.1f}M")


if __name__ == "__main__":
    main()
