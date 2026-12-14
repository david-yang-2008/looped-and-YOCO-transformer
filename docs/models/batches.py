"""按 Q9-50M 约定将连续 token 切成输入与对应的下一个 token 目标。"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer

from prepare_data import TOKENIZER_SHA, ROOT


def load_tokenizer():
    raw = (ROOT / "tokenizer.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != TOKENIZER_SHA:
        raise ValueError("tokenizer.json 校验失败，请重新复制压缩包中的分词器")
    tok = Tokenizer.from_buffer(raw)
    example = tok.encode("I love cats.", add_special_tokens=False).ids
    if tok.get_vocab_size() != 32000 or tok.token_to_id("</s>") != 2 or example != [306, 5360, 274, 1446, 29889]:
        raise ValueError("分词器与 Q9-50M 不匹配")
    return tok


class TokenStream:
    def __init__(self, path, split, seq, batch, world, rank):
        path = Path(path)
        if not (path / "meta.json").is_file():
            raise FileNotFoundError(f"{path} 中未找到数据。请先运行 python prepare_data.py，或加 --smoke 自检。")
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        if (meta["tokenizer_sha256"], meta["dtype"], meta["vocab_size"], meta["eos_id"]) != (
                TOKENIZER_SHA, "<u2", 32000, 2):
            raise ValueError("分词器或数据格式不匹配")
        file = path / (split + ".bin")
        if file.stat().st_size != meta[split + "_tokens"] * 2:
            raise ValueError(f"{file} 长度不符，请检查传输或重新准备数据")
        self.digest = meta[split + "_sha256"]
        if rank == 0:
            digest = hashlib.sha256()
            with file.open("rb") as src:
                for chunk in iter(lambda: src.read(4 * 1024**2), b""):
                    digest.update(chunk)
            if digest.hexdigest() != self.digest:
                raise ValueError(f"{file} 内容校验失败，请重新传输或准备数据")
        self.ids = np.memmap(file, dtype="<u2", mode="r")
        self.batch, self.seq = batch, seq
        self.local_size = batch * seq
        self.global_size = world * self.local_size
        self.start = rank * self.local_size
        self.batches = (len(self.ids) - 1) // self.global_size
        if not self.batches:
            raise ValueError(f"{split} 不足一个全局批次，请减小 batch 或增加样本")

    def get(self, index, device):
        if not 0 <= index < self.batches:
            raise IndexError("批次超出可用范围")
        # 各 rank 按顺序分配相邻片段。输入与下一片的边界只共享一个上下文 token。
        left = index * self.global_size + self.start
        ids = self.ids[left:left + self.local_size + 1].astype(np.int64)
        ids = torch.from_numpy(ids).to(device)
        x = ids[:-1].reshape(self.batch, self.seq)
        y = ids[1:].reshape(self.batch, self.seq)
        return x, y
