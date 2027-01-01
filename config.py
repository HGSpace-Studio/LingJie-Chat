# config.py — LingJie-Chat v1.1 Flash：MiniMoE v2（约 37M）+ 视觉编码器
import os

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PRETRAIN_DIR = os.path.join(DATA_DIR, "pretrain")
CKPT_DIR = os.path.join(ROOT_DIR, "checkpoints")
LOG_DIR = os.path.join(ROOT_DIR, "logs")

TOKENIZER_PATH = os.path.join(CKPT_DIR, "tokenizer.json")
PRETRAIN_CKPT = os.path.join(CKPT_DIR, "pretrain.pt")
SFT_CKPT = os.path.join(CKPT_DIR, "sft.pt")
VISION_CKPT = os.path.join(CKPT_DIR, "vision.pt")
VLM_CKPT = os.path.join(CKPT_DIR, "vlm.pt")

# ===== 词表 / 特殊 token =====
VOCAB_SIZE = 16384
PAD_TOKEN = "<|pad|>"
BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|eos|>"
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
SYSTEM_TOKEN = "<|system|>"
IMAGE_TOKEN = "<|image|>"
SPECIAL_TOKENS = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, IM_START, IM_END,
                  USER_TOKEN, ASSISTANT_TOKEN, SYSTEM_TOKEN, IMAGE_TOKEN]

# ===== 模型（约 12.9M 参数，激活约 8.9M；4GB 显存档位实测最优） =====
DIM = 256
N_LAYERS = 4
N_HEADS = 4
N_KV_HEADS = 2
D_FF = 640
MAX_SEQ_LEN = 512
N_EXPERTS = 4
TOP_K = 2
DROPOUT = 0.0

# ===== LoRA =====
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGETS = ["wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down"]

# ===== 预训练 =====
PRETRAIN_BATCH_TOKENS = 24576     # 每步 token 数（micro_batch 12 * grad_accum 4 * seq_len 512）
PRETRAIN_LR = 2e-3
PRETRAIN_MIN_LR = 2e-4
PRETRAIN_WARMUP = 150
PRETRAIN_WEIGHT_DECAY = 0.1
PRETRAIN_STEPS = 4500             # 约 110M tokens

# ===== SFT =====
SFT_EPOCHS = 2
SFT_BATCH = 16
SFT_LR = 8e-4
SFT_WARMUP = 100
SFT_MAX_LEN = MAX_SEQ_LEN

# ===== 视觉 =====
IMG_SIZE = 32
IMG_CLASSES = 100
VISION_DIM = 512
VISION_TOKENS = 4
VISION_EPOCHS = 44
VISION_BATCH = 128
VISION_LR = 0.1

# ===== VLM 对齐 =====
VLM_EPOCHS = 2
VLM_BATCH = 16
VLM_LR = 5e-4
VLM_PROJ_LR = 1e-3
VLM_TEXT_RATIO = 0.25

GRAD_CLIP = 1.0
