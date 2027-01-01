# arith_gen.py — 合成算术题 / 应用题生成器（带逐步竖式讲解，答案格式统一为 "#### N"）
import random
import re

POS = ["ones", "tens", "hundreds", "thousands", "ten thousands"]

NAMES = ["Tom", "Anna", "Lily", "Jack", "Sam", "Mia", "Ben", "Emma", "Leo", "Zoe",
         "Max", "Ella", "Bob", "Kate", "Jim", "Sara", "Nick", "Amy", "Paul", "Lucy"]
OBJECTS = ["apples", "books", "pencils", "candies", "stickers", "marbles", "oranges",
           "cookies", "cards", "coins", "flowers", "balloons", "stamps", "cupcakes",
           "toy cars", "shells", "buttons", "peaches", "pens", "erasers"]
CONTAINERS = ["bag", "box", "basket", "tray", "jar", "pack"]


def _question_add(a, b):
    return f"What is {a} + {b}?"


def fmt_add(a, b):
    """逐列加法：返回 (solution, answer_str)"""
    da = list(map(int, reversed(str(a))))
    db = list(map(int, reversed(str(b))))
    n = max(len(da), len(db))
    da += [0] * (n - len(da))
    db += [0] * (n - len(db))
    lines, out_digits = [], []
    carry = 0
    for i in range(n):
        s = da[i] + db[i] + carry
        w = s % 10
        new_carry = s // 10
        lines.append(f"{POS[i]}: {da[i]} + {db[i]} + {carry} = {s}, write {w}, carry {new_carry}.")
        out_digits.append(str(w))
        carry = new_carry
    if carry:
        lines.append(f"carry: write {carry}.")
        out_digits.append(str(carry))
    ans = "".join(reversed(out_digits))
    lines.append(f"#### {ans}")
    return "\n".join(lines), ans


def fmt_sub(a, b):
    """逐列减法（a >= b），带借位。"""
    assert a >= b
    da = list(map(int, reversed(str(a))))
    db = list(map(int, reversed(str(b))))
    n = len(da)
    db += [0] * (n - len(db))
    lines, out_digits = [], []
    borrow_in = 0
    for i in range(n):
        top = da[i] - borrow_in
        if top < db[i]:
            top += 10
            borrow_out = 1
        else:
            borrow_out = 0
        d = top - db[i]
        out_digits.append(str(d))
        lines.append(f"{POS[i]}: {top} - {db[i]} = {d}, borrow {borrow_out}.")
        borrow_in = borrow_out
    assert borrow_in == 0
    ans = "".join(reversed(out_digits)).lstrip("0") or "0"
    lines.append(f"#### {ans}")
    return "\n".join(lines), ans


def fmt_mul1(a, b):
    """多位数 × 一位数（b 为 1..9）"""
    assert 1 <= b <= 9
    da = list(map(int, reversed(str(a))))
    lines, out_digits = [], []
    carry = 0
    for i, d in enumerate(da):
        v = d * b + carry
        w = v % 10
        nc = v // 10
        lines.append(f"{POS[i]}: {d} * {b} + {carry} = {v}, write {w}, carry {nc}.")
        out_digits.append(str(w))
        carry = nc
    if carry:
        lines.append(f"carry: write {carry}.")
        out_digits.append(str(carry))
    ans = "".join(reversed(out_digits))
    lines.append(f"#### {ans}")
    return "\n".join(lines), ans


def make_table():
    a = random.randint(1, 9)
    b = random.randint(1, 9)
    q = f"What is {a} × {b}?"
    sol = f"{a} × {b} = {a * b}.\n#### {a * b}"
    return {"kind": "table", "question": q, "solution": sol, "answer": str(a * b)}


def make_div_table():
    b = random.randint(2, 9)
    c = random.randint(2, 9)
    a = b * c
    q = f"What is {a} ÷ {b}?"
    sol = f"{a} ÷ {b} = {c}.\n#### {c}"
    return {"kind": "div", "question": q, "solution": sol, "answer": str(c)}


def make_add(min_digits=2, max_digits=3, kind="add"):
    d1 = random.randint(min_digits, max_digits)
    d2 = random.randint(max(1, min_digits - 1), max_digits)
    a = random.randint(10 ** (d1 - 1), 10 ** d1 - 1)
    b = random.randint(10 ** (d2 - 1), 10 ** d2 - 1) if d2 > 0 else 0
    sol, ans = fmt_add(a, b)
    return {"kind": kind, "question": _question_add(a, b), "solution": sol, "answer": ans}


def make_sub(min_digits=2, max_digits=3, kind="sub"):
    d1 = random.randint(min_digits, max_digits)
    a = random.randint(10 ** (d1 - 1), 10 ** d1 - 1)
    b = random.randint(1, a)
    sol, ans = fmt_sub(a, b)
    return {"kind": kind, "question": f"What is {a} - {b}?", "solution": sol, "answer": ans}


def make_mul1(max_digits=3, kind="mul1"):
    d = random.randint(2, max_digits)
    a = random.randint(10 ** (d - 1), 10 ** d - 1)
    b = random.randint(2, 9)
    sol, ans = fmt_mul1(a, b)
    return {"kind": kind, "question": f"What is {a} * {b}?", "solution": sol, "answer": ans}


# ---------------- 应用题模板 ----------------

def _rand_name_pair():
    a, b = random.sample(NAMES, 2)
    return a, b


def _rand_obj():
    return random.choice(OBJECTS)


def make_word_add():
    name, _ = _rand_name_pair()
    obj = _rand_obj()
    a = random.randint(5, 60)
    b = random.randint(2, 40)
    cands = [
        (f"{name} has {a} {obj}. {name} gets {b} more. How many {obj} does {name} have now?",
         [f"{a} + {b} = {a + b}."], a + b),
        (f"There are {a} {obj} in one box and {b} {obj} in another box. How many {obj} are there in total?",
         [f"{a} + {b} = {a + b}."], a + b),
        (f"{name} picked {a} {obj} in the morning and {b} {obj} in the afternoon. How many {obj} did {name} pick in total?",
         [f"{a} + {b} = {a + b}."], a + b),
    ]
    q, steps, ans = random.choice(cands)
    return {"kind": "word_add", "question": q,
            "solution": "\n".join(steps + [f"#### {ans}"]), "answer": str(ans)}


def make_word_sub():
    name, _ = _rand_name_pair()
    obj = _rand_obj()
    a = random.randint(10, 80)
    b = random.randint(2, a - 1)
    cands = [
        (f"{name} has {a} {obj}. {name} gives {b} {obj} to a friend. How many {obj} does {name} have left?",
         [f"{a} - {b} = {a - b}."], a - b),
        (f"There are {a} {obj} on a table. {b} of them are taken away. How many {obj} are left?",
         [f"{a} - {b} = {a - b}."], a - b),
        (f"{name} had {a} {obj}. {name} lost {b} of them. How many {obj} does {name} still have?",
         [f"{a} - {b} = {a - b}."], a - b),
    ]
    q, steps, ans = random.choice(cands)
    return {"kind": "word_sub", "question": q,
            "solution": "\n".join(steps + [f"#### {ans}"]), "answer": str(ans)}


def make_word_mul():
    name, _ = _rand_name_pair()
    obj = _rand_obj()
    per = random.randint(3, 12)
    n = random.randint(2, 9)
    cont = random.choice(CONTAINERS)
    cands = [
        (f"Each {cont} has {per} {obj}. There are {n} {cont}s. How many {obj} are there in all?",
         [f"{per} × {n} = {per * n}."], per * n),
        (f"{name} buys {n} {cont}s with {per} {obj} in each {cont}. How many {obj} does {name} have?",
         [f"{per} × {n} = {per * n}."], per * n),
    ]
    q, steps, ans = random.choice(cands)
    return {"kind": "word_mul", "question": q,
            "solution": "\n".join(steps + [f"#### {ans}"]), "answer": str(ans)}


def make_word_div():
    name, _ = _rand_name_pair()
    obj = _rand_obj()
    b = random.randint(2, 9)
    c = random.randint(2, 12)
    a = b * c
    q = (f"{name} has {a} {obj} and shares them equally among {b} friends. "
         f"How many {obj} does each friend get?")
    return {"kind": "word_div", "question": q,
            "solution": f"{a} ÷ {b} = {c}.\n#### {c}", "answer": str(c)}


def make_word_two_step():
    name, friend = _rand_name_pair()
    obj = _rand_obj()
    variant = random.choice(["add_sub", "mul_add", "add_mul", "compare"])
    if variant == "add_sub":
        a = random.randint(10, 50)
        b = random.randint(5, 40)
        x = a + b
        c = random.randint(2, x - 1)
        q = (f"{name} has {a} {obj}. {name} buys {b} more, and then gives {c} {obj} to {friend}. "
             f"How many {obj} does {name} have now?")
        steps = [f"{a} + {b} = {x}.", f"{x} - {c} = {x - c}."]
        ans = x - c
    elif variant == "mul_add":
        a = random.randint(2, 9)
        b = random.randint(2, 9)
        c = random.randint(2, 20)
        q = (f"A shop sells {a} {obj} each day. It sells {obj} for {b} days, "
             f"and then sells {c} more. How many {obj} did it sell in total?")
        steps = [f"{a} × {b} = {a * b}.", f"{a * b} + {c} = {a * b + c}."]
        ans = a * b + c
    elif variant == "add_mul":
        a = random.randint(2, 9)
        b = random.randint(2, 9)
        c = random.randint(2, 20)
        q = (f"Each box holds {a} {obj}. {name} has {b} boxes and {c} extra {obj}. "
             f"How many {obj} does {name} have in total?")
        steps = [f"{a} × {b} = {a * b}.", f"{a * b} + {c} = {a * b + c}."]
        ans = a * b + c
    else:
        a = random.randint(10, 60)
        b = random.randint(3, 30)
        q = (f"{name} has {a} {obj}. {friend} has {b} more {obj} than {name}. "
             f"How many {obj} does {friend} have?")
        steps = [f"{a} + {b} = {a + b}."]
        ans = a + b
    return {"kind": "word_two", "question": q,
            "solution": "\n".join(steps + [f"#### {ans}"]), "answer": str(ans)}


def random_sample(rng=None):
    """随机出一条题（预训练/SFT 语料混合用）。"""
    r = rng or random
    choice = r.random()
    if choice < 0.18:
        return make_add(2, 3, kind="add")
    if choice < 0.36:
        return make_sub(2, 3, kind="sub")
    if choice < 0.50:
        return make_mul1(3, kind="mul1")
    if choice < 0.58:
        return make_table()
    if choice < 0.64:
        return make_div_table()
    if choice < 0.74:
        return make_word_add()
    if choice < 0.83:
        return make_word_sub()
    if choice < 0.90:
        return make_word_mul()
    if choice < 0.94:
        return make_word_div()
    return make_word_two_step()


def pretrain_text(sample):
    """预训练文本格式（与聊天回复格式一致）。"""
    return f"Question: {sample['question']}\nAnswer:\n{sample['solution']}"


def extract_answer(text):
    """从模型回复中抽取最终数值答案（字符串）。"""
    if text is None:
        return None
    t = text.replace(",", "")
    m = re.findall(r"####\s*\$?\s*(-?\d+(?:\.\d+)?)", t)
    if m:
        return m[-1]
    m = re.findall(r"(?:answer is|Answer:|answer:)\s*\$?\s*(-?\d+(?:\.\d+)?)", t)
    if m:
        return m[-1]
    nums = re.findall(r"-?\d+(?:\.\d+)?", t)
    return nums[-1] if nums else None


def answers_equal(pred, gold):
    if pred is None:
        return False
    try:
        return abs(float(pred) - float(str(gold).replace(",", ""))) < 1e-6
    except Exception:
        return str(pred).strip() == str(gold).strip()


if __name__ == "__main__":
    random.seed(0)
    # 自检：竖式结果必须与 Python 计算一致
    for _ in range(3000):
        s = random_sample()
        a = extract_answer(s["solution"])
        q = s["question"]
        if s["kind"] in ("add", "sub", "mul1", "table", "div"):
            expr = q.replace("What is ", "").replace("?", "").replace("×", "*").replace("÷", "/")
            assert abs(float(eval(expr)) - float(a)) < 1e-9, (q, a)
        assert a == s["answer"], s
    for _ in range(2000):
        s = random_sample()
        if s["kind"].startswith("word"):
            # 用步骤里的算术复算
            lines = [l for l in s["solution"].splitlines() if "=" in l]
            val = None
            for l in lines:
                lhs, rhs = l.rstrip(".").split("=")
                lhs_v = eval(lhs.replace("×", "*").replace("÷", "/"))
                val = eval(rhs)
                assert abs(lhs_v - val) < 1e-9, l
            assert abs(float(val) - float(s["answer"])) < 1e-9, s
    print("arith_gen self-test OK")
    for s in [random_sample() for _ in range(3)]:
        print("Q:", s["question"])
        print(s["solution"])
        print("---")
