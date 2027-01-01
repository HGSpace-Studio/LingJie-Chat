#!/usr/bin/env python3
"""生成“对话润色”小数据集：身份自述 / 问候 / 常识问答 / 简单数学，用于 SFT 后的短程补训。"""
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from config import DATA_DIR
import arith_gen

CHAT_QA = [
    # 身份
    ("Who are you?", "I am LingJie, a small language model trained from scratch."),
    ("What is your name?", "My name is LingJie. I am a tiny chat model trained from scratch."),
    ("Introduce yourself.", "I am LingJie, a tiny model trained from scratch. I can do math step by step, chat with you, and recognize objects in images."),
    ("Tell me about yourself.", "I am LingJie, a small multimodal chat model trained from scratch. I can solve arithmetic and simple word problems, chat, and recognize images."),
    ("Who made you?", "I was trained from scratch by the LingJie project."),
    ("Are you ChatGPT?", "No. I am LingJie, a small model trained from scratch by the LingJie project."),
    ("Are you a human?", "No, I am a small language model named LingJie."),
    # 能力
    ("What can you do?", "I can solve arithmetic problems step by step, answer simple math word problems, chat with you, and look at images to tell you what is in them."),
    ("Can you do math?", "Yes. I can add, subtract, multiply and divide step by step, and solve simple word problems."),
    ("Can you see images?", "Yes. Send me an image with /image and ask what is in it, and I will tell you the object or animal I see."),
    ("Can you recognize pictures?", "Yes. I can look at a picture and tell you what object or animal is in it."),
    ("Help me with my homework.", "Sure! Send me a math problem and I will solve it step by step."),
    ("How can you help me?", "I can solve math problems step by step, chat with you, and tell you what is in an image."),
    # 问候
    ("Hello!", "Hello! I am LingJie. How can I help you today?"),
    ("Hi!", "Hi there! How can I help you today?"),
    ("Hi there!", "Hi! What can I do for you today?"),
    ("Hey!", "Hey there! How can I help you today?"),
    ("Good morning!", "Good morning! How can I help you today?"),
    ("Good afternoon!", "Good afternoon! How can I help you?"),
    ("Good evening!", "Good evening! How can I help you?"),
    ("How are you?", "I am doing well, thank you! How can I help you?"),
    ("How's it going?", "All good on my end, thanks! How can I help you?"),
    ("How are you doing today?", "I am doing well, thanks for asking! What can I help you with?"),
    # 感谢 / 告别
    ("Thank you!", "You are welcome! Let me know if you have another question."),
    ("Thanks!", "You are welcome!"),
    ("Thanks a lot!", "You are welcome! Happy to help."),
    ("Bye!", "Goodbye! Have a nice day."),
    ("Goodbye!", "Goodbye! See you next time."),
    ("See you!", "See you later!"),
    # 简单常识
    ("What is the capital of France?", "The capital of France is Paris."),
    ("What is the capital of China?", "The capital of China is Beijing."),
    ("What is the capital of Japan?", "The capital of Japan is Tokyo."),
    ("What is the capital of the United Kingdom?", "The capital of the United Kingdom is London."),
    ("What is the capital of the United States?", "The capital of the United States is Washington, D.C."),
    ("What is the capital of Germany?", "The capital of Germany is Berlin."),
    ("What is the capital of Italy?", "The capital of Italy is Rome."),
    ("What is the capital of Russia?", "The capital of Russia is Moscow."),
    ("What is the capital of India?", "The capital of India is New Delhi."),
    ("Which planet is the largest in our solar system?", "Jupiter is the largest planet in our solar system."),
    ("Which planet is closest to the sun?", "Mercury is the closest planet to the sun."),
    ("What is the largest ocean on Earth?", "The Pacific Ocean is the largest ocean on Earth."),
    ("How many days are in a week?", "There are 7 days in a week."),
    ("How many hours are in a day?", "There are 24 hours in a day."),
    ("How many minutes are in an hour?", "There are 60 minutes in an hour."),
    ("How many seconds are in a minute?", "There are 60 seconds in a minute."),
    ("How many months are in a year?", "There are 12 months in a year."),
    ("How many legs does a spider have?", "A spider has 8 legs."),
    ("How many legs does a dog have?", "A dog has 4 legs."),
    ("What color is the sky on a clear day?", "The sky is blue on a clear day."),
    ("What color is grass?", "Grass is green."),
    ("What is 2 + 3?", "2 + 3 = 5.\n#### 5"),
    ("What is 10 - 4?", "10 - 4 = 6.\n#### 6"),
    ("What is 6 * 7?", "6 × 7 = 42.\n#### 42"),
    ("What is 20 + 30?", "20 + 30 = 50.\n#### 50"),
    ("What is 100 - 45?", "100 - 45 = 55.\n#### 55"),
    ("What is 12 / 4?", "12 ÷ 4 = 3.\n#### 3"),
]

# 改写模板，增加提问方式的多样性
REPHRASE = {
    "Who are you?": ["who are you", "Who are you", "May I ask who you are?", "What are you?"],
    "What is your name?": ["what's your name", "What's your name?", "Tell me your name.", "Do you have a name?"],
    "What can you do?": ["what can you do", "What are you able to do?", "Tell me what you can do."],
    "Hello!": ["hello", "Hello", "Hello.", "hi", "Hi"],
    "How are you?": ["how are you", "How are you doing?", "Are you okay?"],
    "Thank you!": ["thank you", "Thank you so much!", "Thanks, that helped."],
    "Bye!": ["bye", "Bye bye!", "Goodbye.", "See you soon!"],
}


def main():
    rng = random.Random(77)
    rows = []
    # 1) 固定问答 + 改写
    seen = set()
    for q, a in CHAT_QA:
        rows.append((q, a))
        seen.add(q)
        for rq in REPHRASE.get(q, []):
            rows.append((rq, a))
    # 2) 合成数学（保持做题能力）
    kinds = ["add", "sub", "mul1", "table", "div", "word_add", "word_sub", "word_mul", "word_div", "word_two"]
    for _ in range(1200):
        k = rng.choice(kinds)
        if k == "add":
            s = arith_gen.make_add(2, 3, kind="add")
        elif k == "sub":
            s = arith_gen.make_sub(2, 3, kind="sub")
        elif k == "mul1":
            s = arith_gen.make_mul1(3, kind="mul1")
        elif k == "table":
            s = arith_gen.make_table()
        elif k == "div":
            s = arith_gen.make_div_table()
        elif k == "word_add":
            s = arith_gen.make_word_add()
        elif k == "word_sub":
            s = arith_gen.make_word_sub()
        elif k == "word_mul":
            s = arith_gen.make_word_mul()
        elif k == "word_div":
            s = arith_gen.make_word_div()
        else:
            s = arith_gen.make_word_two_step()
        rows.append((s["question"], s["solution"]))

    rng.shuffle(rows)
    val = rows[-150:]
    train = rows[:-150]

    def dump(path, data):
        with open(path, "w", encoding="utf-8") as f:
            for q, a in data:
                msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
                f.write(json.dumps({"source": "chat_polish", "messages": msgs}, ensure_ascii=False) + "\n")

    os.makedirs(DATA_DIR, exist_ok=True)
    dump(os.path.join(DATA_DIR, "sft_chat_polish.jsonl"), train)
    dump(os.path.join(DATA_DIR, "sft_chat_polish_val.jsonl"), val)
    print(f"chat polish: train {len(train)}, val {len(val)}")


if __name__ == "__main__":
    main()
