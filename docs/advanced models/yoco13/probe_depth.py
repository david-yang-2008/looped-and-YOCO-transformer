"""CPU-only smoke check of a gated 4x3+1 student. No optimizer or parameter updates.
This module also defines the YOCO-13 student and the full-vocabulary distillation loss.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from compare_teachers import HERE, MODELS, checkpoint_path, Stories110M, digest, swap_boundaries


class GrownYOCO(nn.Module):
    """Re-use trained layers ABCD, add a third read pass and one independent self-attention block."""
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.third_norms = copy.deepcopy(base.backbone.second_norms)
        self.tail = copy.deepcopy(base.backbone.layers[-1])
        self.gates = nn.Parameter(torch.zeros(5))

    def forward(self, ids, cache=None):
        old = () if not cache else tuple(cache[i] for i in range(5))
        total_old = old[0][0].shape[2] if old else 0
        end = total_old + ids.size(1)
        pos = torch.arange(total_old, end, device=ids.device)
        future = torch.arange(end, device=ids.device)[None, :] > pos[:, None]
        net = self.base
        x, stored = net.backbone(net.embed(ids), past_kv=old[:4] or None, use_cache=True)
        for i, block in enumerate(net.backbone.layers):
            proposal, _ = block(x, pos, future, shared=stored[3], norms=self.third_norms[i])
            x = x + self.gates[i] * (proposal - x)
        proposal, new_kv = self.tail(x, pos, future, past=old[4] if old else None)
        x = x + self.gates[4] * (proposal - x)
        if cache is not None:
            cache.update(enumerate(stored + (new_kv,)))
        return F.linear(net.norm(x), net.embed.weight)


def dense_loss(logits, labels, teacher, *, alpha=0.5, temperature=1.0, chunk=64):
    """Labels are already next-token targets. Average CE and forward KL per token."""
    s = logits.flatten(0, 1)
    t = teacher.detach().flatten(0, 1)
    y = labels.flatten()
    if s.shape != t.shape or len(y) != len(s) or temperature <= 0 or not 0 <= alpha <= 1:
        raise ValueError('Unaligned tokens or invalid distillation settings')
    ce, kl = s.new_zeros((), dtype=torch.float32), s.new_zeros((), dtype=torch.float32)
    for i in range(0, len(y), chunk):
        sl = slice(i, i + chunk)
        zs = s[sl].float()
        ce = ce + F.cross_entropy(zs, y[sl], reduction='sum')
        kl = kl + F.kl_div(F.log_softmax(zs / temperature, -1),
                          F.softmax(t[sl].float() / temperature, -1), reduction='sum')
    return ((1 - alpha)*ce + alpha*temperature**2*kl) / len(y)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, default=MODELS)
    p.add_argument('--data-dir', type=Path)
    p.add_argument('--checkpoints', type=Path, help='Root of the original checkpoint directories')
    p.add_argument('--weights', type=Path, default=HERE / 'stories110M.bin')
    p.add_argument('--output', type=Path, default=HERE / 'depth_check.json')
    a = p.parse_args()
    torch.set_num_threads(3)
    pack = a.checkpoints or a.project / 'runs_shared68'
    data_dir = a.data_dir or a.project / 'data'
    sys.path.insert(0, str(a.project.resolve()))
    from models import build_model
    train = data_dir / 'train.bin'
    meta = json.loads((train.parent / 'meta.json').read_text(encoding='utf-8'))
    assert digest(train) == meta['train_sha256']
    def load(mode):
        ck = torch.load(checkpoint_path(pack, mode), weights_only=True, map_location='cpu')
        cfg = ck['config']
        assert cfg['mode'] == mode and ck['step'] == 1000
        assert cfg['train_sha256'] == meta['train_sha256'] and cfg['tokenizer_sha256'] == meta['tokenizer_sha256']
        assert cfg['seq']*cfg['batch']*cfg['world']*cfg['accum']*ck['step'] == 32768000
        net = build_model(mode, cfg['ffn_dim'])
        net.load_state_dict(ck['model'])
        return net.eval()

    # First unused 512 targets. No validation text is used to calculate gradients.
    seq = torch.tensor(np.memmap(train, mode='r', dtype='<u2', offset=32768000*2, shape=(513,)).astype('int64'))[None]
    x, y = seq[:, :-1], seq[:, 1:]
    base = load('yoco')
    student = GrownYOCO(base).eval()
    report = {'device': 'cpu', 'sequence_length': x.shape[1], 'train_offset': 32768000,
              'params': sum(w.numel() for w in student.parameters()), 'alpha': 0.5, 'temperature': 1.0}
    with torch.no_grad():
        original = base(x)
        expanded = student(x)
        torch.testing.assert_close(original, expanded, atol=0, rtol=0)
        report['max_logit_error_zero_gates'] = (original-expanded).abs().max().item()
        del original, expanded
        # Nonzero test gates exercise all paths and let the new weights receive gradients.
        student.gates.fill_(0.01)
        cache = {}
        ref = student(x[:, :32])[:, -1]
        student(x[:, :31], cache=cache)
        got = student(x[:, 31:32], cache=cache)[:, -1]
        report['cache_groups'] = len(cache)
        report['max_cache_error'] = (ref - got).abs().max().item()
        assert len(cache) == 5 and all(k.shape[2] == v.shape[2] == 32 for k, v in cache.values())
        torch.testing.assert_close(ref, got, atol=2e-4, rtol=2e-5)
        del cache
    for name in ('standard', 'stories110M'):
        student.zero_grad(set_to_none=True)
        with torch.no_grad():
            if name == 'standard':
                teacher = load(name)(x)
            else:
                # The teacher reads separator 1. Move its mass at 1 back to the student's 2.
                teacher = Stories110M(a.weights)(swap_boundaries(x))
                teacher[..., [1, 2]] = teacher[..., [2, 1]]
        loss = dense_loss(student(x), y, teacher)
        loss.backward()
        assert torch.isfinite(loss) and all(w.grad is not None and torch.isfinite(w.grad).all()
                                            for w in student.parameters())
        report[name] = {'loss': loss.item(), 'gate_grad': student.gates.grad.tolist(),
                        'tail_q_grad_norm': student.tail.wq.weight.grad.norm().item(),
                        'all_parameter_gradients_present_and_finite': True}
        del teacher, loss
    print(json.dumps(report, indent=2))
    a.output.write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
