# LingJie-Chat v1.1 Flash — 从零训练的 12.9M 迷你 MoE 对话模型

LingJie（灵杰，前身 Nova LLM）是一个**纯 PyTorch 从零实现**的微型对话模型项目：自研 BPE tokenizer → 多源公开语料预训练 → LoRA SFT → 本地推理，**不依赖任何预训练权重**。仓库内附带训练好的权重，克隆后装好依赖即可对话。

## 当前状态（v1.1）

| 能力 | 状态 | 实测 |
|---|---|---|
| 英文简单故事续写（预训练） | ✅ 完成 | val loss 3.029 / ppl 20.7 |
| 逐步竖式算术（加减/一位数乘/乘除表） | ✅ 完成 | 合成评测 **97.4%**（974/1000） |
| 1–2 步简单应用题 | ✅ 完成 | 合成评测 92%–100% |
| 身份 / 问候 / 能力问答 | ✅ 完成（对话润色） | 见下方样例 |
| 真实小学应用题 GSM8K（test 前 300 题） | ⚠️ 有限 | **1.0%**（3/300） |
| 看图识物（CIFAR-100） | ⚠️ 未完成 | 视觉编码器只训到 8/30 轮（test top-1 55% 中间态），多模态对齐与 `/image` 未完成 |
| 开放常识问答 | ⚠️ 不稳定 | 12.9M 参数容量有限，部分常识会答错 |

> v1.1 相对 v1.0：原仓库指向的 `checkpoints/`、`minimoe/`、`data/` 均已缺失，因此 v1.1 在保留旧 SFT 数据（`sft_english_custom.jsonl`）的基础上重建了完整流水线，并把模型从 8M 字符级升级为 12.9M BPE 版（数字逐位切分，便于竖式计算）。

## 模型架构（约 12.85M 参数，激活约 8.9M）

| 组件 | 配置 |
|---|---|
| LLM | MiniMoE v2：4 层 Transformer decoder，dim=256 |
| 注意力 | 4 头 GQA（2 个 KV 头），RoPE，RMSNorm 前置 |
| FFN | SwiGLU（`D_FF=640`），MoE 4 专家 top-2 路由 + 负载均衡辅助损失 |
| 上下文长度 | 512 token |
| Tokenizer | 自研 byte-level BPE，词表 16384，**数字逐位切分**（`347` → `3`,`4`,`7`），含对话/图像特殊 token |
| 微调 | LoRA（r=16, alpha=32, dropout=0.05），注入 `wq/wk/wv/wo/w_gate/w_up/w_down`，推理前合并 |
| 视觉（进行中） | 32×32 ResNet-18 风格编码器（11.2M，CIFAR-100 100 类）+ 视觉投影器（2×2 特征 → 4 个 256 维软 token） |

## 快速开始

```bash
pip install -r requirements.txt
python chat.py            # 默认 GPU（无 GPU 自动回退 CPU）
python chat.py --cpu      # 强制 CPU
python chat.py --temp 0.7 # 采样模式（默认贪心）
```

对话命令：`quit` 退出，`/reset` 清空历史；`/image <图片路径> [问题]` 看图提问（需完成视觉对齐阶段，当前仓库未包含该权重）。

```
You: hello
AI : Hello! I am LingJie. How can I help you today?
You: what is your name
AI : My name is LingJie. I am a tiny chat model trained from scratch.
You: What is 347 + 289?
AI : ones: 7 + 9 + 0 = 16, write 6, carry 1.
     tens: 4 + 8 + 1 = 13, write 3, carry 1.
     hundreds: 3 + 2 + 1 = 6, write 6, carry 0.
     #### 636
You: Tom has 24 apples. Tom gets 15 more. How many apples does Tom have now?
AI : 24 + 15 = 39.
     #### 39
```

## 评测结果（2027-01-02，`eval.py --skip-vision`）

**合成数学题（每类 100 题，贪心解码）**

| 类别 | 正确率 | 类别 | 正确率 |
|---|---|---|---|
| 2–3 位加法竖式 | 97% | 一位数乘法竖式 | 100% |
| 2–3 位减法竖式 | 92% | 乘法表 | 100% |
| 整除表 | 100% | 加/减/乘/除应用题 | 92%–100% |
| 两步应用题 | 96% | **总计** | **97.4%（974/1000）** |

- **GSM8K test（前三 300 题）**：1.0%（3/300）—— 12.9M 参数只能覆盖模板化算术与简单应用题，真实竞赛级应用题基本不会。

## 仓库结构

```
├── config.py                 # 模型 / 训练 / 视觉 全局配置
├── model.py                  # MiniMoE v2（GQA + RoPE + SwiGLU MoE + LoRA / merged_state_dict）
├── vision.py                 # 32x32 视觉编码器 + 视觉投影器（视觉阶段进行中）
├── vocab.py                  # byte-level BPE tokenizer 封装 + 对话模板
├── arith_gen.py              # 合成算术/应用题生成器（竖式讲解，答案格式 #### N）
├── chat.py                   # 本地推理（多轮对话 + /image）
├── eval.py                   # 评测：合成算术/应用题、GSM8K 子集、CIFAR-100 看图 QA
├── validate_sft.py           # 校验 SFT 数据格式与 token 长度
├── sft_english_custom.jsonl  # 旧版自定义 SFT 数据（已并入新 SFT 训练）
├── eval_report.md / .json    # 本次评测结果
├── scripts/
│   ├── fetch_data.py         # 多线程分块下载 Hugging Face 数据集
│   ├── train_tokenizer.py    # 训练 16k BPE tokenizer（数字逐位切分）
│   ├── prepare_pretrain.py   # 语料 tokenize 成 uint16 bin（180M tokens）
│   ├── prepare_sft.py        # 构建 SFT 数据（126k 条）
│   ├── train_pretrain.py     # 预训练（多源混合采样）
│   ├── train_sft.py          # LoRA SFT（长度分桶 batch）
│   ├── make_chat_polish.py   # 生成对话润色数据集
│   ├── train_vision.py       # CIFAR-100 视觉编码器训练
│   └── train_vlm.py          # 视觉-语言对齐（投影器 + LoRA）
├── checkpoints/
│   ├── tokenizer.json        # 16k BPE 词表
│   ├── pretrain.pt           # 预训练权重（step 4000 / 4500，val 3.029）
│   └── sft.pt                # SFT + 对话润色后的最终权重（推荐推理用）
└── logs/                     # 训练日志与指标（未入库）
```

## 训练数据（全部来自公开数据集）

| 阶段 | 来源 | 用量 |
|---|---|---|
| 预训练 | TinyStories / FineWeb-Edu / OpenWebMath / 合成算术题 | 55M / 85M / 20M / 20M tokens，共 180M（实际训练约 98M） |
| 预训练验证 | TinyStories valid + FineWeb-Edu 留出 | 4.7M tokens |
| SFT（126k 条） | 合成竖式算术 36k、合成应用题 25k、GSM8K train 7.5k、Orca-Math 20k、MetaMathQA 20k、Alpaca-cleaned 12k、SmolTalk 5k、旧自定义 592、身份 19 | 1 epoch |
| 对话润色（1132 条） | 身份/问候/感谢/告别/简单常识 + 合成数学混合 | 10 epochs |
| 视觉（未完成） | CIFAR-100（50k train / 10k test） | 8/30 epochs |

## 复现训练

```bash
python scripts/fetch_data.py        # 下载数据到 data/raw（约 4GB）
python scripts/train_tokenizer.py   # -> checkpoints/tokenizer.json
python scripts/prepare_pretrain.py  # -> data/pretrain/*.bin
python scripts/prepare_sft.py       # -> data/sft_train.jsonl (126k)
python scripts/train_pretrain.py --steps 4500
python scripts/make_chat_polish.py
python scripts/train_vision.py      # 视觉编码器（本次只跑到 8/30 轮）
python scripts/train_sft.py --epochs 1 --lr 8e-4
python scripts/train_sft.py --init checkpoints/sft.pt \
    --train-file data/sft_chat_polish.jsonl --val-file data/sft_chat_polish_val.jsonl \
    --epochs 10 --lr 6e-4 --warmup 15 --out checkpoints/sft_polish.pt
python scripts/train_vlm.py         # 视觉-语言对齐（尚未执行）
python eval.py                      # 评测
```

训练硬件：单张 RTX 3050 Laptop 4GB（35W 功耗墙）。预训练 4000 步约 76 分钟（约 21–25k tok/s），SFT 1 epoch 约 10 分钟，对话润色约 40 秒。

## 已知限制

- 12.9M 参数、约 1 亿 token 训练量，只相当于教学/玩具级模型；开放域知识、长推理、多轮复杂对话都会翻车。
- 仅支持英文；中文输入不在训练分布内。
- 算术能力集中在**列竖式与简单应用题**；对未标注“逐步求解”的真实考试题（GSM8K）只有 1% 左右。
- 开放常识问答不稳定（例如部分首都/星期题会答错），不要当知识库使用。
- 视觉部分目前只有训练到 55% top-1 的 CIFAR-100 编码器中间产物，且未做多模态对齐，`chat.py` 的 `/image` 暂时不可用。
- 推理默认贪心解码较稳；`--temp` 过高时小模型容易出现重复循环。

## 协议

[MIT](LICENSE) © HGSpace Studio
