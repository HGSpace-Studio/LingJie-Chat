# validate_sft.py — 校验 SFT 数据格式与 token 长度（使用项目实际 tokenizer）
import json
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from config import DATA_DIR, TOKENIZER_PATH, SFT_MAX_LEN
from vocab import Tokenizer, render_chat


def main():
    tk = Tokenizer.load(TOKENIZER_PATH)
    for name in ("sft_train.jsonl", "sft_val.jsonl"):
        path = os.path.join(DATA_DIR, name)
        if not os.path.exists(path):
            print(f"missing: {path}")
            continue
        total, over, bad_role, empty = 0, 0, 0, 0
        lengths = []
        sources = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                total += 1
                sources[obj.get("source", "?")] = sources.get(obj.get("source", "?"), 0) + 1
                msgs = obj["messages"]
                if not all(m["role"] in ("user", "assistant", "system") for m in msgs):
                    bad_role += 1
                if any(not m["content"].strip() for m in msgs):
                    empty += 1
                ids = render_chat(tk, msgs, add_generation_prompt=False, add_eos=True)
                lengths.append(len(ids))
                if len(ids) > SFT_MAX_LEN:
                    over += 1
        lengths = lengths or [0]
        print(f"== {name}: total={total} over_MAX({SFT_MAX_LEN})={over} bad_role={bad_role} empty={empty} "
              f"len min/avg/max={min(lengths)}/{sum(lengths)/len(lengths):.1f}/{max(lengths)}")
        print("   sources:", dict(sorted(sources.items(), key=lambda x: -x[1])))


if __name__ == "__main__":
    main()
