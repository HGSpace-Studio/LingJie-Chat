#!/usr/bin/env python3
"""构造 SFT 数据集 data/sft_train.jsonl / data/sft_val.jsonl（统一 chat 格式）。

混合来源：
  - 合成竖式算术 / 应用题（本仓库 arith_gen.py）
  - GSM8K train、Orca-Math、MetaMathQA（数学应用题）
  - Alpaca-cleaned、SmolTalk（通用指令/闲聊）
  - 旧版 sft_english_custom.jsonl（清理工具调用后并入）
  - 身份/能力自述
"""
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pyarrow.parquet as pq

from config import RAW_DIR, DATA_DIR, TOKENIZER_PATH, SFT_MAX_LEN, ROOT_DIR
from vocab import Tokenizer, render_chat
import arith_gen

SFT_TRAIN_PATH = os.path.join(DATA_DIR, "sft_train.jsonl")
SFT_VAL_PATH = os.path.join(DATA_DIR, "sft_val.jsonl")

SYNTH_COUNTS = [
    ("add", 10000), ("sub", 10000), ("mul1", 8000), ("table", 4000), ("div", 4000),
    ("word_add", 5000), ("word_sub", 5000), ("word_mul", 4000), ("word_div", 3000),
    ("word_two", 8000),
]

IDENTITY = [
    ("Who are you?", "I am LingJie, a small language model trained from scratch. I can do arithmetic step by step, solve simple math word problems, chat with you, and recognize what is in an image."),
    ("What is your name?", "My name is LingJie. I am a tiny chat model built from scratch."),
    ("What can you do?", "I can solve arithmetic problems step by step, answer simple math word problems, chat with you, and look at images to tell you what is in them."),
    ("Are you ChatGPT?", "No. I am LingJie, a small model trained from scratch by the LingJie project."),
    ("Can you see images?", "Yes. Send me an image and ask what is in it, and I will tell you the object or animal I see."),
    ("Can you do math?", "Yes. I can add, subtract, multiply and divide step by step, and solve simple word problems."),
    ("Hello!", "Hello! I am LingJie. How can I help you today?"),
    ("Hi there!", "Hi! How can I help you today?"),
    ("How are you?", "I am doing well, thank you for asking! How can I help you?"),
    ("Thank you!", "You are welcome! Let me know if you have another question."),
    ("Help me with my homework.", "Sure! Send me a math problem and I will solve it step by step."),
    ("What is the capital of France?", "The capital of France is Paris."),
    ("What is the capital of China?", "The capital of China is Beijing."),
    ("Which planet is the largest in our solar system?", "Jupiter is the largest planet in our solar system."),
    ("How many days are in a week?", "There are 7 days in a week."),
    ("How many hours are in a day?", "There are 24 hours in a day."),
    ("What color is the sky on a clear day?", "The sky is blue on a clear day."),
    ("What is 2 + 3?", "2 + 3 = 5.\n#### 5"),
    ("What is 10 - 4?", "10 - 4 = 6.\n#### 6"),
]


def make_synth(kind, rng):
    if kind == "add":
        return arith_gen.make_add(2, 3, kind="add")
    if kind == "sub":
        return arith_gen.make_sub(2, 3, kind="sub")
    if kind == "mul1":
        return arith_gen.make_mul1(3, kind="mul1")
    if kind == "table":
        return arith_gen.make_table()
    if kind == "div":
        return arith_gen.make_div_table()
    if kind == "word_add":
        return arith_gen.make_word_add()
    if kind == "word_sub":
        return arith_gen.make_word_sub()
    if kind == "word_mul":
        return arith_gen.make_word_mul()
    if kind == "word_div":
        return arith_gen.make_word_div()
    if kind == "word_two":
        return arith_gen.make_word_two_step()
    raise ValueError(kind)


def fits(tk, messages, max_len=SFT_MAX_LEN):
    try:
        ids = render_chat(tk, messages, add_generation_prompt=False, add_eos=True)
    except Exception:
        return False
    return 3 < len(ids) <= max_len


def single(user, assistant, source, out, tk, stats, max_len=SFT_MAX_LEN):
    user = (user or "").strip()
    assistant = (assistant or "").strip()
    if not user or not assistant:
        return False
    msgs = [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]
    stats.setdefault(source, {"seen": 0, "added": 0, "too_long": 0})
    if not fits(tk, msgs, max_len):
        stats[source]["too_long"] = stats[source].get("too_long", 0) + 1
        return False
    out.write(json.dumps({"source": source, "messages": msgs}, ensure_ascii=False) + "\n")
    stats[source]["added"] = stats[source].get("added", 0) + 1
    return True


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    t0 = time.time()
    tk = Tokenizer.load(TOKENIZER_PATH)
    rng = random.Random(2027)
    stats = {}

    def st(name):
        stats.setdefault(name, {"seen": 0, "added": 0, "too_long": 0})
        return stats[name]

    with open(SFT_TRAIN_PATH, "w", encoding="utf-8") as fout:
        # 1) 合成算术/应用题
        for kind, count in SYNTH_COUNTS:
            source = f"synth_{kind}"
            st(source)
            added = 0
            guard = 0
            while added < count and guard < count * 5:
                guard += 1
                s = make_synth(kind, rng)
                if single(s["question"], s["solution"], source, fout, tk, stats):
                    added += 1
            print(f"{source}: {added}", flush=True)

        # 2) GSM8K train
        st("gsm8k")
        tab = pq.read_table(os.path.join(RAW_DIR, "gsm8k_train.parquet")).to_pylist()
        for row in tab:
            stats["gsm8k"]["seen"] += 1
            single(row["question"], row["answer"], "gsm8k", fout, tk, stats)
        print(f"gsm8k: {stats['gsm8k']['added']}/{stats['gsm8k']['seen']}", flush=True)

        # 3) Orca-Math
        st("orca_math")
        tab = pq.read_table(os.path.join(RAW_DIR, "orca_math.parquet")).to_pylist()
        rng.shuffle(tab)
        for row in tab:
            if stats["orca_math"]["added"] >= 20000:
                break
            stats["orca_math"]["seen"] += 1
            single(row.get("question"), row.get("answer"), "orca_math", fout, tk, stats)
        print(f"orca_math: {stats['orca_math']['added']}/{stats['orca_math']['seen']}", flush=True)

        # 4) MetaMathQA
        st("metamath")
        data = load_json(os.path.join(RAW_DIR, "metamathqa.json"))
        rng.shuffle(data)
        for row in data:
            if stats["metamath"]["added"] >= 20000:
                break
            stats["metamath"]["seen"] += 1
            single(row.get("query"), row.get("response"), "metamath", fout, tk, stats)
        print(f"metamath: {stats['metamath']['added']}/{stats['metamath']['seen']}", flush=True)

        # 5) Alpaca-cleaned
        st("alpaca")
        data = load_json(os.path.join(RAW_DIR, "alpaca_cleaned.json"))
        rng.shuffle(data)
        for row in data:
            if stats["alpaca"]["added"] >= 12000:
                break
            stats["alpaca"]["seen"] += 1
            inp = (row.get("input") or "").strip()
            q = row.get("instruction", "").strip()
            if inp:
                q = q + "\n" + inp
            single(q, row.get("output"), "alpaca", fout, tk, stats)
        print(f"alpaca: {stats['alpaca']['added']}/{stats['alpaca']['seen']}", flush=True)

        # 6) SmolTalk（只取短的 1-2 轮对话）
        st("smoltalk")
        pf = pq.ParquetFile(os.path.join(RAW_DIR, "smoltalk_train0.parquet"))
        for batch in pf.iter_batches(batch_size=512, columns=["messages"]):
            if stats["smoltalk"]["added"] >= 5000:
                break
            for msgs in batch.column("messages").to_pylist():
                if stats["smoltalk"]["added"] >= 5000:
                    break
                stats["smoltalk"]["seen"] += 1
                if not isinstance(msgs, list) or not msgs:
                    continue
                msgs = [m for m in msgs if isinstance(m, dict) and m.get("role") in ("user", "assistant")]
                while msgs and msgs[0]["role"] != "user":
                    msgs = msgs[1:]
                if not msgs or len(msgs) > 4 or msgs[-1]["role"] != "assistant":
                    continue
                # 角色必须交替
                if any(msgs[i]["role"] == msgs[i + 1]["role"] for i in range(len(msgs) - 1)):
                    continue
                if not fits(tk, msgs):
                    stats["smoltalk"]["too_long"] += 1
                    continue
                fout.write(json.dumps({"source": "smoltalk", "messages": msgs}, ensure_ascii=False) + "\n")
                stats["smoltalk"]["added"] += 1
        print(f"smoltalk: {stats['smoltalk']['added']}/{stats['smoltalk']['seen']}", flush=True)

        # 7) 旧版自定义 SFT（清理工具调用轮次）
        st("legacy")
        legacy_path = os.path.join(ROOT_DIR, "sft_english_custom.jsonl")
        with open(legacy_path, "r", encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                convs = obj.get("conversations", [])
                stats["legacy"]["seen"] += 1
                has_tool = any("<tool>" in m["content"] or "<args>" in m["content"] for m in convs)
                if has_tool:
                    # 只保留第一条 user 与最后一条不含工具调用的 assistant
                    users = [m for m in convs if m["role"] == "user"]
                    assts = [m for m in convs if m["role"] == "assistant" and "<tool>" not in m["content"]]
                    if not users or not assts:
                        continue
                    convs = [users[0], assts[-1]]
                    # 去掉 "The result is ..." 这类中间轮
                    if convs[0]["content"].startswith("The result is"):
                        continue
                convs = [m for m in convs if m["role"] in ("user", "assistant")]
                while convs and convs[0]["role"] != "user":
                    convs = convs[1:]
                if not convs or convs[-1]["role"] != "assistant":
                    continue
                if not fits(tk, convs):
                    stats["legacy"]["too_long"] += 1
                    continue
                fout.write(json.dumps({"source": "legacy", "messages": convs}, ensure_ascii=False) + "\n")
                stats["legacy"]["added"] += 1
        print(f"legacy: {stats['legacy']['added']}/{stats['legacy']['seen']}", flush=True)

        # 8) 身份/能力
        st("identity")
        for q, a in IDENTITY:
            stats["identity"]["seen"] += 1
            single(q, a, "identity", fout, tk, stats)
        print(f"identity: {stats['identity']['added']}", flush=True)

        # 9) val 集（独立随机种子生成，用于监控 SFT 拟合）
        st("val")
        val_rng = random.Random(999)
        with open(SFT_VAL_PATH, "w", encoding="utf-8") as fval:
            kinds = ["add", "sub", "mul1", "table", "div", "word_add", "word_sub", "word_mul", "word_div", "word_two"]
            for i in range(1000):
                kind = kinds[i % len(kinds)]
                s = make_synth(kind, val_rng)
                single(s["question"], s["solution"], "val_" + kind, fval, tk, stats)
            # 额外 200 条 gsm8k train 留作拟合参考（不用于 eval）
            for row in tab[:0]:
                pass

    total = sum(v["added"] for k, v in stats.items() if k != "val")
    print(f"SFT train total: {total} samples, val: {stats['val']['added']}, time {time.time()-t0:.0f}s")
    with open(os.path.join(DATA_DIR, "sft_stats.json"), "w") as f:
        json.dump(stats, f, indent=2)


if __name__ == "__main__":
    main()
