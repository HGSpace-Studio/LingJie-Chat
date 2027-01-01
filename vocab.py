# vocab.py — Byte-Level BPE Tokenizer（HF tokenizers）+ 对话模板
from tokenizers import Tokenizer as HFTokenizer
from tokenizers import models, pre_tokenizers, decoders, trainers, processors, Regex

from config import (TOKENIZER_PATH, VOCAB_SIZE, SPECIAL_TOKENS,
                    PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, IM_START, IM_END,
                    USER_TOKEN, ASSISTANT_TOKEN, SYSTEM_TOKEN, IMAGE_TOKEN)


def train_bpe(texts, vocab_size=VOCAB_SIZE, save_path=None):
    """用文本迭代器训练 byte-level BPE tokenizer。"""
    tok = HFTokenizer(models.BPE(unk_token=None))
    # 数字逐位切开（前面最多带一个空格）：算术题里每一位数字都是独立 token，便于逐步竖式计算
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(r" ?\d| ?[^\s\d]+|\s+"), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False),
    ])
    tok.decoder = decoders.ByteLevel()
    tok.post_processor = processors.ByteLevel(trim_offsets=False)
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train_from_iterator(texts, trainer=trainer)
    if save_path:
        tok.save(save_path)
    return tok


class Tokenizer:
    def __init__(self, backend):
        self.backend = backend
        self.stoi = dict(backend.get_vocab())
        self.itos = {v: k for k, v in self.stoi.items()}
        self.pad_id = self.stoi[PAD_TOKEN]
        self.bos_id = self.stoi[BOS_TOKEN]
        self.eos_id = self.stoi[EOS_TOKEN]
        self.im_start_id = self.stoi[IM_START]
        self.im_end_id = self.stoi[IM_END]
        self.user_id = self.stoi[USER_TOKEN]
        self.assistant_id = self.stoi[ASSISTANT_TOKEN]
        self.system_id = self.stoi[SYSTEM_TOKEN]
        self.image_id = self.stoi[IMAGE_TOKEN]

    @classmethod
    def load(cls, path=None):
        path = path or TOKENIZER_PATH
        return cls(HFTokenizer.from_file(path))

    def save(self, path=None):
        self.backend.save(path or TOKENIZER_PATH)

    def __len__(self):
        return self.backend.get_vocab_size()

    def encode(self, text):
        return self.backend.encode(text, add_special_tokens=False).ids

    def decode(self, ids, skip_special=True):
        return self.backend.decode(list(ids), skip_special_tokens=skip_special)


def role_token_id(tokenizer, role):
    if role == "user":
        return tokenizer.user_id
    if role == "assistant":
        return tokenizer.assistant_id
    if role == "system":
        return tokenizer.system_id
    raise ValueError(f"unknown role: {role}")


def render_chat(tokenizer, messages, add_generation_prompt=True, add_eos=True,
                loss_mask=False):
    """把消息列表编码成 token id 序列（含特殊 token）。

    messages: [{"role": "user"/"assistant"/"system", "content": str}]
    返回 (ids, mask) 或 ids；mask=1 表示训练时计算 loss 的位置（仅 assistant 回复）。
    """
    ids = [tokenizer.bos_id]
    mask = [0]

    def add(tokens, m):
        ids.extend(tokens)
        mask.extend([m] * len(tokens))

    nl = tokenizer.encode("\n")
    for msg in messages:
        role = msg["role"]
        role_tok = role_token_id(tokenizer, role)
        is_asst = (role == "assistant")
        add([tokenizer.im_start_id, role_tok] + nl, 0)
        content_ids = tokenizer.encode(msg["content"])
        add(content_ids, 1 if is_asst else 0)
        add([tokenizer.im_end_id], 1 if is_asst else 0)
    if add_generation_prompt:
        add([tokenizer.im_start_id, tokenizer.assistant_id] + nl, 0)
    if add_eos:
        add([tokenizer.eos_id], 1)

    if loss_mask:
        return ids, mask
    return ids
