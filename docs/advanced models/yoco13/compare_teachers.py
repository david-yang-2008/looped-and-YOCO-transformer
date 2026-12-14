"""Reproduce the TinyStories teacher check. No parameter updates or network requests.

Run with the project's Python. Optional flags --project <models-dir> --weights <stories110M.bin>.
Weights: https://huggingface.co/karpathy/tinyllamas/blob/main/stories110M.bin
Legacy FP32 weight layout: https://github.com/karpathy/llama2.c/blob/master/export.py
Story boundaries: https://github.com/karpathy/llama2.c/blob/master/tinystories.py
"""
import argparse
import gc
import hashlib
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
MODELS = HERE.parents[1] / 'models'
SHA = '515267168726a1ed1317a64a408492e6af3b67c1f71c5bd98c01d9d721803a24'


def checkpoint_path(root, mode):
    # Also accept flat exports named yoco_best.pt, standard_best.pt and loop_best.pt.
    path = root / mode / 'best.pt'
    return path if path.is_file() else root / (mode + '_best.pt')


def digest(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def swap_boundaries(ids):
    # 1 is the story separator in the teacher, 2 in Q9. This permutation is its own inverse.
    return torch.where((ids == 1) | (ids == 2), 3 - ids, ids)


class Stories110M:
    """Direct FP32 inference from the author's original binary. No external model code."""
    def __init__(self, path):
        if digest(path) != SHA:
            raise ValueError('Wrong stories110M.bin SHA256')
        with path.open('rb') as stream:
            config = struct.unpack('<7i', stream.read(28))
        d, h, n, heads, kv_heads, vocab, context = config
        if config != (768, 2048, 12, 12, 12, 32000, 1024):
            raise ValueError(config)
        buf = torch.from_numpy(np.memmap(path, mode='c', offset=28, dtype='<f4'))
        sizes = [(vocab, d), (n, d), *[(n, d, d)] * 4, (n, d),
                 (n, h, d), (n, d, h), (n, h, d), (d,),
                 (context, d // heads // 2), (context, d // heads // 2)]
        parts = buf.split([math.prod(s) for s in sizes])
        (self.embed, self.attnorm, self.q, self.k, self.v, self.o, self.ffnorm,
         self.gate, self.down, self.up, self.final, self.cos, self.sin) = [
             x.view(s) for x, s in zip(parts, sizes)]
        self.n, self.heads, self.d = n, heads, d

    def __call__(self, ids):
        b, length = ids.shape
        c, s = self.cos[:length, None], self.sin[:length, None]
        def rope(x):
            first, second = x.reshape(b, length, self.heads, -1, 2).unbind(-1)
            return torch.stack((first*c - second*s, first*s + second*c), -1).flatten(-2).transpose(1, 2)
        def norm(x, gain):
            return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-5) * gain
        x = self.embed[ids]
        for i in range(self.n):
            a = norm(x, self.attnorm[i])
            q, k = rope(F.linear(a, self.q[i])), rope(F.linear(a, self.k[i]))
            v = F.linear(a, self.v[i]).view(b, length, self.heads, -1).transpose(1, 2)
            z = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            x = x + F.linear(z.transpose(1, 2).reshape(b, length, self.d), self.o[i])
            a = norm(x, self.ffnorm[i])
            x = x + F.linear(F.silu(F.linear(a, self.gate[i])) * F.linear(a, self.up[i]), self.down[i])
        return F.linear(norm(x, self.final), self.embed)


@torch.inference_mode()
def evaluate(net, data, indices, align=False):
    losses, boundary, correct = [], [], []
    for i in indices:
        seq = torch.tensor(data[i*512:i*512+513].astype(np.int64))
        boundary.append(seq[1:] == 2)
        if align:
            # Permuting the target labels is equivalent to permuting logits for CE.
            seq = swap_boundaries(seq)
        logits = net(seq[:-1].unsqueeze(0))[0]
        losses.append(F.cross_entropy(logits, seq[1:], reduction='none'))
        correct.append(logits.argmax(-1) == seq[1:])
    loss = torch.cat(losses).double()
    mask = torch.cat(boundary)
    return {'tokens': len(loss), 'boundary_tokens': int(mask.sum()), 'CE': loss.mean().item(),
            'PPL': math.exp(loss.mean().item()), 'PPL_without_boundary_targets': math.exp(loss[~mask].mean().item()),
            'accuracy': torch.cat(correct).double().mean().item()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, default=MODELS)
    p.add_argument('--data-dir', type=Path)
    p.add_argument('--checkpoints', type=Path, help='Root of the original checkpoint directories')
    p.add_argument('--weights', type=Path, default=HERE / 'stories110M.bin')
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--blocks', type=int, default=64)
    p.add_argument('--output', type=Path, default=HERE / 'teacher_check.json')
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    pack = a.checkpoints or a.project / 'runs_shared68'
    data_dir = a.data_dir or a.project / 'data'
    sys.path.insert(0, str(a.project.resolve()))
    from models import build_model
    valid = data_dir / 'validation.bin'
    valid_sha, tok_sha = digest(valid), digest(a.project / 'tokenizer.json')
    data = np.memmap(valid, mode='r', dtype='<u2')
    total = (len(data)-1) // 512
    if not 0 < a.blocks <= total - 16 or (data == 1).any():
        raise ValueError('Check the number of validation blocks and story boundaries')
    groups = {'original_16': list(range(16)),
              'spread': np.linspace(16, total-1, a.blocks, dtype=int).tolist()}
    results = {'validation_sha256': valid_sha, 'tokenizer_sha256': tok_sha, 'torch': str(torch.__version__),
               'external_model_sha256': SHA, 'block_indices': groups, 'results': {}}
    for mode in ('standard', 'yoco', 'stories110M', 'loop'):
        start = time.perf_counter()
        if mode == 'stories110M':
            net = Stories110M(a.weights)
        else:
            state = torch.load(checkpoint_path(pack, mode), weights_only=True, map_location='cpu')
            cfg = state['config']
            assert (cfg['mode'], state['step'], cfg['validation_sha256'], cfg['tokenizer_sha256']) == (mode, 1000, valid_sha, tok_sha)
            if cfg['seq'] != 512 or cfg['world'] * cfg['batch'] * cfg['eval_batches'] != 16:
                raise ValueError('The original validation window must contain 16 blocks of 512 tokens')
            net = build_model(mode, cfg['ffn_dim']).eval()
            net.load_state_dict(state['model'])
            del state
        for split, indices in groups.items():
            row = evaluate(net, data, indices, align=mode == 'stories110M')
            print(mode, split, row, 'seconds', round(time.perf_counter() - start, 1), flush=True)
            results['results'].setdefault(mode, {})[split] = row
            a.output.write_text(json.dumps(results, indent=2), encoding='utf-8')
        del net
        gc.collect()


if __name__ == '__main__':
    main()
