# LingJie-Chat v1.1 Flash 评测报告

- 时间：2027-01-02 00:09:56
- 设备：cuda
- 耗时：128s

## 合成数学题（每题 200 token 内逐步求解）

| 类别 | 正确率 |
|---|---|
| add | 97.0% (100) |
| sub | 92.0% (100) |
| mul1 | 100.0% (100) |
| table | 100.0% (100) |
| div | 100.0% (100) |
| word_add | 97.0% (100) |
| word_sub | 92.0% (100) |
| word_mul | 100.0% (100) |
| word_div | 100.0% (100) |
| word_two | 96.0% (100) |
| **总计** | **97.4%** |

## GSM8K（test 前 300 题）

- 准确率：**1.0%**

## 对话样例

**User:** Who are you?

```
I am LingJie, a small language model trained from scratch.
```

**User:** What can you do?

```
I can solve arithmetic problems step by step, answer simple math word problems, chat with you, and look at images to tell you what is in them.
```

**User:** What is 347 + 289?

```
ones: 7 + 9 + 0 = 16, write 6, carry 1.
tens: 4 + 8 + 1 = 13, write 3, carry 1.
hundreds: 3 + 2 + 1 = 6, write 6, carry 7.
carry: write 7.
#### 7636
```

**User:** What is 503 - 168?

```
ones: 13 - 8 = 5, borrow 1.
tens: 9 - 6 = 3, borrow 1.
hundreds: 4 - 1 = 3, borrow 0.
#### 335
```

**User:** What is 47 * 6?

```
ones: 7 * 6 + 0 = 42, write 2, carry 4.
tens: 4 * 6 + 4 = 28, write 8, carry 2.
carry: write 2.
#### 282
```

**User:** Tom has 24 apples. Tom gets 15 more. How many apples does Tom have now?

```
24 + 15 = 39.
#### 39
```

**User:** Each bag has 8 candies. There are 6 bags. How many candies are there in all?

```
8 × 6 = 48.
#### 48
```

**User:** What is the capital of China?

```
The capital of China is London.
```

**User:** Hello!

```
Hello! I am LingJie. How can I help you today?
```

