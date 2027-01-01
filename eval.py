#!/usr/bin/env python3
"""评测 LingJie-Chat v1.1 Flash：合成算术/应用题、GSM8K 子集、CIFAR-100 图像问答、对话样例。"""
import argparse
import json
import os
import random
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import numpy as np
import pyarrow.parquet as pq
import torch

from config import RAW_DIR, VISION_TOKENS, IMAGE_TOKEN, MAX_SEQ_LEN
from vocab import Tokenizer, render_chat
import arith_gen
from chat import load_all
from train_vision import load_cifar, decode_image, to_tensor, CLASSES

CLASSES_SPACED = [c.replace("_", " ") for c in CLASSES]


@torch.no_grad()
def batch_generate_text(tk, model, questions, device, max_new_tokens=192, batch_size=32):
    order = sorted(range(len(questions)), key=lambda i: len(tk.encode(questions[i])))
    results = [""] * len(questions)
    for s in range(0, len(order), batch_size):
        idxs = order[s:s + batch_size]
        ids_list = [render_chat(tk, [{"role": "user", "content": questions[i]}],
                                add_generation_prompt=True, add_eos=False) for i in idxs]
        B = len(idxs)
        maxlen = max(len(x) for x in ids_list)
        x = torch.full((B, maxlen), tk.pad_id, dtype=torch.long)
        am = torch.zeros((B, maxlen), dtype=torch.long)
        for r, ids in enumerate(ids_list):
            x[r, maxlen - len(ids):] = torch.tensor(ids)
            am[r, maxlen - len(ids):] = 1
        x, am = x.to(device), am.to(device)
        embeds = model.embed(x)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            gen = model.generate_from_embeds(
                embeds, max_new_tokens=max_new_tokens, temperature=0.0,
                eos_ids=[tk.im_end_id, tk.eos_id], attention_mask=am)
        stop = (tk.im_end_id, tk.eos_id)
        for r, i in enumerate(idxs):
            g = gen[r].tolist()
            for k, t in enumerate(g):
                if t in stop:
                    g = g[:k]
                    break
            results[i] = tk.decode(g)
    return results


@torch.no_grad()
def batch_generate_vision(tk, model, projector, encoder, imgs, device,
                          questions=None, batch_size=128, max_new_tokens=16):
    """imgs: list of (3,32,32) tensors。返回回复文本列表。"""
    n = len(imgs)
    replies = [""] * n
    if questions is None:
        questions = ["What is in this image?"] * n
    for s in range(0, n, batch_size):
        chunk = imgs[s:s + batch_size]
        qs = questions[s:s + batch_size]
        ib = torch.stack(chunk).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            _, _, fmap = encoder(ib)
        B = len(chunk)
        ids_list = []
        for q in qs:
            content = f"{IMAGE_TOKEN} {IMAGE_TOKEN} {IMAGE_TOKEN} {IMAGE_TOKEN} {q}"
            ids_list.append(render_chat(tk, [{"role": "user", "content": content}],
                                        add_generation_prompt=True, add_eos=False))
        maxlen = max(len(x) for x in ids_list)
        x = torch.full((B, maxlen), tk.pad_id, dtype=torch.long)
        am = torch.zeros((B, maxlen), dtype=torch.long)
        img_pos = []
        for r, ids in enumerate(ids_list):
            x[r, maxlen - len(ids):] = torch.tensor(ids)
            am[r, maxlen - len(ids):] = 1
            pos = (x[r] == tk.image_id).nonzero(as_tuple=False).flatten()
            img_pos.append(pos[-VISION_TOKENS:] if len(pos) >= VISION_TOKENS else pos)
        x, am = x.to(device), am.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            embeds = model.embed(x)
            vis = projector(fmap).to(embeds.dtype)  # (B, 4, D)
            for r in range(B):
                pos = img_pos[r].to(device)
                embeds[r, pos] = vis[r, :len(pos)]
            gen = model.generate_from_embeds(
                embeds, max_new_tokens=max_new_tokens, temperature=0.0,
                eos_ids=[tk.im_end_id, tk.eos_id], attention_mask=am)
        stop = (tk.im_end_id, tk.eos_id)
        for r in range(B):
            g = gen[r].tolist()
            for k, t in enumerate(g):
                if t in stop:
                    g = g[:k]
                    break
            replies[s + r] = tk.decode(g)
    return replies


def match_class(reply, gold_name):
    r = reply.lower()
    if gold_name in r:
        return True
    # 检查是否给出了其他类别名
    for name in sorted(CLASSES_SPACED, key=len, reverse=True):
        if name != gold_name and name in r:
            return False
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--n-synth", type=int, default=100, help="每个算术类别题数")
    ap.add_argument("--n-gsm8k", type=int, default=300)
    ap.add_argument("--n-vision", type=int, default=10000)
    ap.add_argument("--skip-vision", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "eval_report.md"))
    args = ap.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    print(f"device: {device}", flush=True)
    tk, model, projector, vision = load_all(device)
    if vision is not None:
        vck = torch.load(os.path.join(ROOT, "checkpoints", "vision.pt"),
                         map_location="cpu", weights_only=False)
        vision_classes = len(vck.get("classes", CLASSES))
    t0 = time.time()
    report = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "device": str(device)}

    # ---------------- 1) 合成算术 / 应用题 ----------------
    rng = random.Random(20270101)
    kinds = [
        ("add", lambda: arith_gen.make_add(2, 3, kind="add")),
        ("sub", lambda: arith_gen.make_sub(2, 3, kind="sub")),
        ("mul1", lambda: arith_gen.make_mul1(3, kind="mul1")),
        ("table", arith_gen.make_table),
        ("div", arith_gen.make_div_table),
        ("word_add", arith_gen.make_word_add),
        ("word_sub", arith_gen.make_word_sub),
        ("word_mul", arith_gen.make_word_mul),
        ("word_div", arith_gen.make_word_div),
        ("word_two", arith_gen.make_word_two_step),
    ]
    synth_results = {}
    all_correct, all_total = 0, 0
    for name, fn in kinds:
        samples = [fn() for _ in range(args.n_synth)]
        qs = [s["question"] for s in samples]
        reps = batch_generate_text(tk, model, qs, device, max_new_tokens=200, batch_size=48)
        correct = 0
        wrong_examples = []
        for s, rep in zip(samples, reps):
            pred = arith_gen.extract_answer(rep)
            if arith_gen.answers_equal(pred, s["answer"]):
                correct += 1
            elif len(wrong_examples) < 3:
                wrong_examples.append({"q": s["question"], "gold": s["answer"],
                                       "pred": pred, "reply": rep[:200]})
        acc = correct / len(samples)
        synth_results[name] = {"acc": acc, "n": len(samples), "wrong_examples": wrong_examples}
        all_correct += correct
        all_total += len(samples)
        print(f"[synth] {name:10s} {correct}/{len(samples)} = {acc:.1%}", flush=True)
    report["synthetic"] = synth_results
    report["synthetic_overall"] = all_correct / max(all_total, 1)
    print(f"[synth] OVERALL {all_correct}/{all_total} = {report['synthetic_overall']:.1%}", flush=True)

    # ---------------- 2) GSM8K test 子集 ----------------
    gsm = pq.read_table(os.path.join(RAW_DIR, "gsm8k_test.parquet")).to_pylist()
    gsm = gsm[:args.n_gsm8k]
    qs = [r["question"] for r in gsm]
    reps = batch_generate_text(tk, model, qs, device, max_new_tokens=260, batch_size=32)
    correct = 0
    correct_raw = 0  # 不加指令前缀
    examples = []
    for r, rep in zip(gsm, reps):
        gold = r["answer"].split("####")[-1].strip().replace(",", "")
        pred = arith_gen.extract_answer(rep)
        if arith_gen.answers_equal(pred, gold):
            correct += 1
        elif len(examples) < 5:
            examples.append({"q": r["question"][:160], "gold": gold, "pred": pred,
                             "reply": rep[:260]})
    gsm_acc = correct / max(len(gsm), 1)
    print(f"[gsm8k] {correct}/{len(gsm)} = {gsm_acc:.1%}", flush=True)
    report["gsm8k"] = {"acc": gsm_acc, "n": len(gsm), "examples": examples}

    # ---------------- 3) 图像识别（CIFAR-100 test） ----------------
    if not args.skip_vision and vision is not None and projector is not None:
        te_imgs, te_labels = load_cifar(os.path.join(RAW_DIR, "cifar100_test.parquet"))
        n_vis = min(args.n_vision, len(te_labels))
        idxs = list(range(n_vis))
        tensors = [to_tensor(decode_image(te_imgs[i]), train=False) for i in idxs]
        # 3a) 编码器直接分类精度
        correct_cls = 0
        with torch.no_grad():
            for s in range(0, n_vis, 256):
                ib = torch.stack(tensors[s:s + 256]).to(device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    logits, _, _ = vision(ib)
                pred = logits.float().argmax(-1).cpu()
                gold = torch.tensor([te_labels[i] for i in idxs[s:s + 256]])
                correct_cls += (pred == gold).sum().item()
        cls_acc = correct_cls / n_vis
        print(f"[vision] encoder classifier top1: {correct_cls}/{n_vis} = {cls_acc:.1%}", flush=True)

        # 3b) 完整对话管线（图像 -> LLM 回答）
        t_v = time.time()
        reps = batch_generate_vision(tk, model, projector, vision, tensors, device,
                                     batch_size=128, max_new_tokens=16)
        correct_qa = 0
        vis_examples = []
        for j, i in enumerate(idxs):
            gold = CLASSES_SPACED[te_labels[i]]
            if match_class(reps[j], gold):
                correct_qa += 1
            if len(vis_examples) < 8:
                vis_examples.append({"gold": gold, "reply": reps[j][:80]})
        qa_acc = correct_qa / n_vis
        print(f"[vision] full pipeline QA acc: {correct_qa}/{n_vis} = {qa_acc:.1%} "
              f"({time.time()-t_v:.0f}s)", flush=True)
        report["vision"] = {"n": n_vis, "encoder_top1": cls_acc, "pipeline_qa": qa_acc,
                            "examples": vis_examples}
    else:
        report["vision"] = None
        print("[vision] skipped (vlm/vision checkpoint missing)", flush=True)

    # ---------------- 4) 对话样例 ----------------
    chat_prompts = [
        "Who are you?",
        "What can you do?",
        "What is 347 + 289?",
        "What is 503 - 168?",
        "What is 47 * 6?",
        "Tom has 24 apples. Tom gets 15 more. How many apples does Tom have now?",
        "Each bag has 8 candies. There are 6 bags. How many candies are there in all?",
        "What is the capital of China?",
        "Hello!",
    ]
    reps = batch_generate_text(tk, model, chat_prompts, device, max_new_tokens=200, batch_size=16)
    chat_out = []
    print("\n=== chat samples ===")
    for q, a in zip(chat_prompts, reps):
        print(f"User: {q}\nAI  : {a}\n")
        chat_out.append({"user": q, "assistant": a})
    report["chat_samples"] = chat_out

    report["elapsed_sec"] = time.time() - t0
    with open(os.path.join(ROOT, "eval_report.json"), "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # markdown 报告
    lines = [f"# LingJie-Chat v1.1 Flash 评测报告", "",
             f"- 时间：{report['time']}",
             f"- 设备：{report['device']}",
             f"- 耗时：{report['elapsed_sec']:.0f}s", "",
             "## 合成数学题（每题 200 token 内逐步求解）", "",
             "| 类别 | 正确率 |", "|---|---|"]
    for name, r in synth_results.items():
        lines.append(f"| {name} | {r['acc']:.1%} ({r['n']}) |")
    lines.append(f"| **总计** | **{report['synthetic_overall']:.1%}** |")
    lines += ["", f"## GSM8K（test 前 {len(gsm)} 题）", "", f"- 准确率：**{gsm_acc:.1%}**"]
    if report["vision"]:
        v = report["vision"]
        lines += ["", f"## 图像识别（CIFAR-100 test，{v['n']} 张）", "",
                  f"- 视觉编码器直接分类 top-1：**{v['encoder_top1']:.1%}**",
                  f"- 完整对话管线（看图回答）准确率：**{v['pipeline_qa']:.1%}**", "",
                  "样例："]
        for e in v["examples"]:
            lines.append(f"- 标注 `{e['gold']}` → 模型：{e['reply']}")
    lines += ["", "## 对话样例", ""]
    for c in chat_out:
        lines += [f"**User:** {c['user']}", "", "```", c["assistant"], "```", ""]
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nreport saved: {args.out} / eval_report.json")


if __name__ == "__main__":
    main()
