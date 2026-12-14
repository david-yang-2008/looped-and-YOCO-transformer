"""运行 python prepare_data.py，或同时传入 --train-file 和 --validation-file 使用本地文本。
每篇故事以 <|endoftext|> 分隔，首尾去空白，保留篇内换行。只需安装 tokenizers。
"""

import argparse
import hashlib
import json
import sys
from array import array
from contextlib import ExitStack
from itertools import islice
from pathlib import Path
from urllib.request import urlopen

import tokenizers

ROOT = Path(__file__).resolve().parent
TOKENIZER_SHA = "bcd04f0eadf90287bd26e1a183ac487d8a141b09b06aecb7725bbdd343640f2e"
REV = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
BASE = f"https://huggingface.co/datasets/roneneldan/TinyStories/resolve/{REV}"
FILES = {
    "train": ("TinyStories-train.txt", "c5cf5e22ff13614e830afbe61a99fbcbe8bcb7dd72252b989fa1117a368d401f"),
    "validation": ("TinyStories-valid.txt", "94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4"),
}
EOS = 2


def clean(raw):
    return raw.decode("utf-8-sig").replace("\r\n", "\n").strip()


def stories(stream, expected_sha):
    # 按字节分块，分隔符和多字节字符都可能跨块。
    tail = b""
    digest = hashlib.sha256()
    seen = False
    while chunk := stream.read(65536):
        digest.update(chunk)
        parts = (tail + chunk).split(b"<|endoftext|>")
        tail = parts.pop()
        if len(tail) > 8 * 1024**2:
            raise ValueError("超过 8 MiB 未发现分隔符，请检查 TinyStories 文本格式")
        for raw in parts:
            seen = True
            text = clean(raw)
            if text:
                yield text
    if expected_sha and digest.hexdigest() != expected_sha:
        raise ValueError("官方文件 SHA256 不匹配，可能下载不完整")
    if not seen:
        raise ValueError("输入缺少 <|endoftext|> 分隔符")
    text = clean(tail)
    if text:
        yield text


def encode(tok, texts, dst, split):
    total = count = 0
    digest = hashlib.sha256()
    while batch := list(islice(texts, 256)):
        packed = array("H")
        for item in tok.encode_batch(batch, add_special_tokens=False):
            ids = item.ids
            while ids and ids[-1] == EOS:
                ids.pop()
            packed.extend(ids)
            packed.append(EOS)
        if sys.byteorder == "big":
            packed.byteswap()
        dst.write(packed)
        digest.update(packed)
        total += len(packed)
        count += len(batch)
        if count % 25600 == 0:
            print(f"{split} 已处理 {count:,} 篇，{total:,} tokens", flush=True)
    if count == 0:
        raise ValueError(f"{split} 没有非空故事")
    return count, total, digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data")
    for split in FILES:
        parser.add_argument(f"--{split}-file", type=Path)
        parser.add_argument(f"--max-{split}-stories", type=int, help="只处理前 N 篇，默认全部")
    args = parser.parse_args()
    if bool(args.train_file) != bool(args.validation_file):
        parser.error("本地模式需同时指定两个文本文件")
    if args.train_file and args.train_file.samefile(args.validation_file):
        parser.error("训练和验证不能使用同一文件")
    limits = {"train": args.max_train_stories, "validation": args.max_validation_stories}
    if any(n is not None and n < 1 for n in limits.values()):
        parser.error("篇数上限必须为正整数")

    raw = (ROOT / "tokenizer.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != TOKENIZER_SHA:
        raise ValueError("tokenizer.json 与指定的 TinyLlama 分词器不符")
    tok = tokenizers.Tokenizer.from_buffer(raw)
    tok.no_padding()
    tok.no_truncation()
    if tok.get_vocab_size() != 32000 or tok.id_to_token(EOS) != "</s>" or array("H").itemsize != 2:
        raise ValueError("请检查词表、EOS 或平台 uint16 宽度")

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    if any((out / f).exists() for f in ("train.bin", "validation.bin", "meta.json")):
        parser.error("目标目录已有数据，请换用新的 --out-dir")
    meta = dict(tokenizer_sha256=TOKENIZER_SHA, tokenizers_version=tokenizers.__version__,
                vocab_size=32000, eos_id=EOS, dtype="<u2", source={}, limits=limits,
                revision=None if args.train_file else REV)
    # 独占创建文件。两个划分都成功后才写元数据，异常时只清理本次新建的文件。
    with ExitStack() as rollback:
        for split, (name, sha) in FILES.items():
            path = getattr(args, f"{split}_file")
            source = str(path.resolve()) if path else f"{BASE}/{name}"
            meta["source"][split] = source
            print(f"读取 {source}", flush=True)
            target = out / f"{split}.bin"
            with (path.open("rb") if path else urlopen(source, timeout=120)) as src, target.open("xb") as dst:
                rollback.callback(target.unlink, missing_ok=True)
                texts = stories(src, None if path else sha)
                count, total, digest = encode(tok, islice(texts, limits[split]), dst, split)
            meta[f"{split}_stories"] = count
            meta[f"{split}_tokens"] = total
            meta[f"{split}_sha256"] = digest
            print(f"{split} 共 {count:,} 篇，{total:,} tokens", flush=True)
        target = out / "meta.json"
        with target.open("x", encoding="utf-8") as file:
            rollback.callback(target.unlink, missing_ok=True)
            json.dump(meta, file, ensure_ascii=False, indent=2)
        rollback.pop_all()
    print(f"已完成，输出目录为 {out.resolve()}")


if __name__ == "__main__":
    main()
