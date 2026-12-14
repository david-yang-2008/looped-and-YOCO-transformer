"""针对小组仓库 54ffab6 的独立评测。运行方式与适用范围见 README.md。"""
import argparse
import csv
import hashlib
import json
import random
import statistics as st
import sys
from pathlib import Path
from urllib.request import urlopen

from tokenizers import Tokenizer

PREVIEW = ("https://datasets-server.huggingface.co/first-rows?"
           "dataset=roneneldan%2FTinyStories&config=default&split=validation")
CONTEXTS = (32, 64, 128)
TARGET, PROMPT, GEN = 32, 32, 64


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_stories(args):
    if args.preview:
        with urlopen(PREVIEW, timeout=30) as f:
            doc = json.load(f)
        if doc["split"] != "validation" or len(doc["rows"]) != 100:
            raise ValueError("在线预览有变化，请明确传入 --stories")
    elif args.stories.suffix.lower() == ".jsonl":
        with args.stories.open(encoding="utf-8-sig") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)["text"]
        return
    else:
        doc = json.loads(args.stories.read_text(encoding="utf-8-sig"))
    if isinstance(doc, dict):
        if any(r.get("truncated_cells") for r in doc["rows"]):
            raise ValueError("含截断的预览样本")
        yield from (r["row"]["text"] for r in doc["rows"])
    else:
        yield from (r if isinstance(r, str) else r["text"] for r in doc)


def rep4(ids):
    grams = list(zip(ids, ids[1:], ids[2:], ids[3:]))
    return 1 - len(set(grams)) / len(grams) if grams else None


def select(args, tok):
    selected, seen, lengths = [], set(), []
    for text in read_stories(args):
        ids = tok.encode(text, add_special_tokens=False).ids
        if tok.token_to_id("</s>") in ids:
            raise ValueError("每行应为一篇未拼接故事，请去掉已有 EOS")
        key = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        lengths.append(len(ids))
        if len(ids) >= max(CONTEXTS) + TARGET:
            selected.append((key, ids))
    if not selected:
        raise ValueError("没有长度至少 160 token 的独立故事")
    random.Random(args.subset_seed).shuffle(selected)
    selected = selected[:args.limit]
    info = dict(stories=len(lengths), median_tokens=st.median(lengths),
                eligible={str(n): sum(t >= n + TARGET for t in lengths)
                          for n in (32, 64, 128, 192, 256, 384, 512)},
                evaluated=len(selected), subset_seed=args.subset_seed,
                selected_sha256=hashlib.sha256("".join(k for k, _ in selected).encode()).hexdigest(),
                original_rep4=st.mean(rep4(x[PROMPT:PROMPT+GEN]) for _, x in selected))
    return selected, info


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def score(net, stories, device, n, block_far=False):
    """目标为原故事末尾 32 个 token。第一个目标的预测位置是输入的第 n-1 行。"""
    seq = torch.tensor([ids[-(n+TARGET):] for _, ids in stories], device=device)
    h = net.embed(seq[:, :-1])
    hooks, depths = [], []
    if block_far:
        if n != max(CONTEXTS):
            raise ValueError("干预只用于最长上下文")
        def change_mask(module, inputs):
            # 此仓库每次调用的第三个位置参数 future 中，True 表示遮住。
            hidden, pos, future = inputs
            depths.append(len(depths) + 1)
            if depths[-1] >= 5:
                mask = future.clone()
                mask[-TARGET:, :n-min(CONTEXTS)] = True
                return hidden, pos, mask
        for layer in net.backbone.layers:
            hooks.append(layer.register_forward_pre_hook(change_mask))
    try:
        h = net.backbone(h)
    finally:
        for handle in hooks:
            handle.remove()
    if block_far and len(depths) != 8:
        raise ValueError("主干调用次数有变化，需检查干预位置")
    z = F.linear(net.norm(h[:, -TARGET:]), net.embed.weight)
    return F.cross_entropy(z.transpose(1, 2).float(), seq[:, -TARGET:],
                           reduction="none").mean(1).tolist()


def generate(net, stories, args, seed):
    """逐个位置取样，缓存按批次重置。EOS 后的值不计入任何统计。"""
    rng = torch.Generator(device=args.device).manual_seed(seed)
    x = torch.tensor([ids[:PROMPT] for _, ids in stories], device=args.device)
    cache, output = {}, []
    for _ in range(GEN):
        logits = net(x, cache=cache)[:, -1].float()
        if args.decode == "greedy":
            x = logits.argmax(-1, keepdim=True)
        else:
            probs, indices = (logits / 0.8).softmax(-1).sort(descending=True)
            probs = probs.masked_fill(probs.cumsum(-1) - probs >= 0.9, 0)
            x = indices.gather(-1, torch.multinomial(probs, 1, generator=rng))
        output.append(x)
    return torch.cat(output, dim=1).tolist()


def evaluate(path, index, stories, args, tok, token_sha):
    blob = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    cfg = blob["config"]
    if cfg["tokenizer_sha256"].lower() != token_sha:
        raise ValueError("分词器哈希与 checkpoint 不符")
    if cfg["seq"] < max(CONTEXTS) + TARGET - 1:
        raise ValueError("超出训练窗口")
    net = build_model(cfg["mode"], ffn_dim=cfg["ffn_dim"])
    net.load_state_dict(blob["model"], strict=True)
    net.to(args.device).eval()
    tag = f"{index:02d}_{cfg['mode']}"
    eos = tok.token_to_id("</s>")
    meta = dict(label=tag, config=cfg, step=blob["step"], sha256=sha(path))
    meta["tokens"] = meta["step"] * cfg["seq"] * cfg["world"] * cfg["batch"] * cfg["accum"]
    del blob
    rows = []
    for start in range(0, len(stories), args.batch):
        batch = stories[start:start+args.batch]
        ce = {n: score(net, batch, args.device, n) for n in CONTEXTS}
        masked = score(net, batch, args.device, 128, True)
        decoded = generate(net, batch, args, args.seed + start) if args.decode != "none" else None
        for j, (key, ids) in enumerate(batch):
            row = dict(story=key, n_tokens=len(ids), ce32=ce[32][j], ce64=ce[64][j],
                       ce128=ce[128][j], gain=ce[32][j] - ce[128][j],
                       ce_mask=masked[j], mask_cost=masked[j] - ce[128][j])
            if decoded is not None:
                gen = decoded[j]
                if eos in gen:
                    gen = gen[:gen.index(eos)]
                row.update(length=len(gen), early_eos=int(len(gen)<GEN),
                           rep4=rep4(gen) if len(gen)==GEN else None,
                           gold_rep4=rep4(ids[PROMPT:PROMPT+GEN]),
                           generated_ids=json.dumps(gen))
            rows.append(row)
        print(f"{tag}  {len(rows)}/{len(stories)}", flush=True)
    write_csv(args.out / (tag + ".csv"), rows)
    return rows, meta


def mean_ci(values):
    """对同一批故事做有放回抽样，区间只度量故事抽样的不确定性。"""
    n = len(values)
    if n < 2:
        return dict(n=n, mean=values[0] if n else None, ci95=None)
    rng = random.Random(125)
    boot = sorted(sum(rng.choices(values, k=n))/n for _ in range(2000))
    return dict(n=n, mean=st.mean(values), ci95=[boot[49], boot[1949]])


def summarize(results, names, decode):
    keys = ["ce32", "ce64", "ce128", "gain", "mask_cost"]
    if decode != "none":
        keys += ["length", "early_eos", "rep4", "gold_rep4"]
    out = {}
    for key in keys:
        # 对短生成进行配对排除，实际覆盖人数和提前结束比例同时报告。
        keep = [i for i in range(len(results[0]))
                if key not in ("rep4", "gold_rep4") or
                all(rows[i]["rep4"] is not None for rows in results)]
        cols = [[row[i][key] for i in keep] for row in results]
        values = {name: mean_ci(col) for name, col in zip(names, cols)}
        for j in range(1, len(cols)):
            for i in range(j):
                values[f"{names[j]} minus {names[i]}"] = mean_ci(
                    [y-x for x, y in zip(cols[i], cols[j])])
        out[key] = values
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path.cwd())
    p.add_argument("--tokenizer", type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--preview", action="store_true", help="联网读取 TinyStories 验证集前 100 篇")
    group.add_argument("--stories", type=Path, help="每行一个含 text 的 JSON 对象，或 JSON 数组")
    p.add_argument("--checkpoints", type=Path, nargs="+", help="按顺序传入同一训练预算的可信检查点")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--decode", choices=["none","greedy","sample"], default="greedy")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--seed", type=int, default=23, help="生成种子")
    p.add_argument("--subset-seed", type=int, default=9, help="抽故事用的独立种子")
    p.add_argument("--out", type=Path, required=True, help="请指定新目录")
    args = p.parse_args()
    if min(args.batch, args.limit) < 1:
        p.error("batch 和 limit 必须为正数")
    tok = Tokenizer.from_file(str(args.tokenizer))
    if tok.get_vocab_size() != 32000 or tok.token_to_id("</s>") != 2:
        p.error("预期 32000 词表且 EOS 为 2")
    dataset, data = select(args, tok)
    args.out.mkdir(parents=True, exist_ok=False)
    data.update(tokenizer_sha256=sha(args.tokenizer), script_sha256=sha(Path(__file__)))
    print(json.dumps(data, ensure_ascii=False, indent=2))
    write_csv(args.out/"stories.csv", [dict(story=k,n_tokens=len(x)) for k,x in dataset])
    summary = {"data":data}
    if args.checkpoints:
        global torch, F, build_model
        import torch
        import torch.nn.functional as F
        sys.path.insert(0, str(args.repo.resolve()/"models"))
        from models import build_model
        if args.device == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        torch.manual_seed(args.seed)
        summary.update(torch_version=str(torch.__version__), device=args.device,
                       batch=args.batch, seed=args.seed, decode=args.decode,
                       source={k:sha(args.repo/"models"/k) for k in ("models.py","backbones.py")})
        results, meta = [], []
        with torch.inference_mode():
            for j,path in enumerate(args.checkpoints, 1):
                rows, cfg = evaluate(path, j, dataset, args, tok, data["tokenizer_sha256"])
                results.append(rows)
                meta.append(cfg)
        summary["models"] = meta
        names = [m["label"] for m in meta]
        summary["paired"] = summarize(results, names, args.decode)
        keys = ("seq", "ffn_dim", "train_sha256", "validation_sha256", "seed", "lr", "precision")
        warnings = [key for key in keys if len({m["config"][key] for m in meta})>1]
        warnings += [key for key in ("tokens","step") if len({m[key] for m in meta})>1]
        summary["different_conditions"] = warnings
        if warnings:
            print("警告，比较条件不一致", warnings)
    with (args.out/"summary.json").open("x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, allow_nan=False)


if __name__ == "__main__":
    main()
