"""Inference-only, paired, within-call activation patching for the YOCO experiment.

Run with Python, PyTorch 2.5.1 and NumPy. See README.md for offline inputs.
The prefixes, evaluation tokens and story bootstrap follow P0-2.
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent / "kv_supplement"
REFERENCE = OUT.parent / "kv_reuse_5000"
sys.path.insert(0, str(ROOT))
from probes_ext import heldout, resamples, boot, digest, writecsv, LM, Q, CUT
from net import _attention

CONDITIONS = ["mask", "restore_gate", "restore_up", "restore_ffn"]
torch.set_num_threads(6)


def checkpoint(seed):
    if seed == 9:
        return ROOT / "weights/yoco.pt"
    return ROOT / f"terminal_models/P1-yoco_s{seed}.pt"


def score(m, h, tgt):
    logp = F.linear(m.norm(h), m.embed.weight).log_softmax(-1)
    return -logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).mean(1), logp


def validate_full(m, x, call, variants):
    """Direct full-sequence check, independently patching only the second use."""
    layer = m.backbone.layers[call-5]
    saved = {}
    handles = []
    counts = {}
    mode = None

    def make_hook(name):
        def hook(module, inputs, out):
            counts[name] = counts.get(name, 0) + 1
            if counts[name] != 2:
                return
            if mode is None:
                saved[name] = out[:, -Q:].clone()
            elif mode == "restore_" + name:
                patched = out.clone()
                patched[:, -Q:] = saved[name]
                return patched
        return hook

    try:
        for key, sub in [('gate', layer.gate), ('up', layer.up), ('ffn', layer.down)]:
            handles.append(sub.register_forward_hook(make_hook(key)))
        m.backbone(m.embed(x))
        for mode, value in variants.items():
            counts.clear()
            ref = m.backbone(m.embed(x), blocks={call: CUT})[:, -Q:]
            assert list(counts.values()) == [2, 2, 2]
            torch.testing.assert_close(ref, value, atol=1e-4, rtol=2e-5)
    finally:
        for hook in handles:
            hook.remove()


@torch.inference_mode()
def batch_run(m, tokens, check):
    x, tgt = tokens[:, :-1], tokens[:, -Q:]
    cap = []
    h = m.backbone(m.embed(x), capture=cap)
    ce, logp = score(m, h[:, -Q:], tgt)
    prob = logp.exp()
    _, _, k, v = cap[3]
    pos = torch.arange(x.size(1)-Q, x.size(1), dtype=torch.float32)
    d = k.shape[-1]
    ang = pos[:, None] * (10000.0 ** (-torch.arange(0, d, 2).float()/d))
    angles = (ang.cos(), ang.sin())
    rows = []
    for call in (5, 8):
        # YOCO never rewrites KV in pass two. Only the last Q states can change.
        layer = m.backbone.layers[call-5]
        norm2 = m.backbone.second_norms[call-5][1]
        prev = cap[call-2][0][:, -Q:]
        q = cap[call-1][1][:, :, -Q:]
        def residual(cut):
            a = _attention(q, k, v, False, cut).transpose(1, 2).reshape_as(prev)
            return prev + layer.wo(a)
        uc, um = residual(0), residual(CUT)
        yc, ym = norm2(uc), norm2(um)
        gc, gm = F.silu(layer.gate(yc)), F.silu(layer.gate(ym))
        ac, am = layer.up(yc), layer.up(ym)
        clean_ffn = layer.down(gc * ac)
        hc = cap[call-1][0][:, -Q:]
        torch.testing.assert_close(uc + clean_ffn, hc, atol=1e-4, rtol=2e-5)
        ffn = [layer.down(gm * am), layer.down(gc * am), layer.down(gm * ac), clean_ffn]
        variants = {}
        for condition, branch in zip(CONDITIONS, ffn):
            z = um + branch
            change_ratio = (z - hc).flatten(1).norm(dim=1) / (um - uc).flatten(1).norm(dim=1)
            for idx in range(call-4, 4):
                z = m.backbone.layers[idx](
                    z, angles, past=None, shared=(k, v), norms=m.backbone.second_norms[idx],
                    local=False, cutoff=0)[0]
            variants[condition] = z
            loss, lp = score(m, z, tgt)
            kl = (prob * (logp-lp)).sum(-1).mean(-1)
            rows.append((call, condition, torch.stack([ce, loss-ce, kl, change_ratio], 1).tolist()))
        if check:
            validate_full(m, x, call, variants)
    return rows


def summary(rows, seed, stories, draws):
    values = {(r['story'], r['call'], r['condition']): r for r in rows}
    out = []
    for metric in ('delta_ce', 'kl', 'change_ratio'):
        by_call = {}
        for call in (5, 8):
            by_call[call] = {
                key: np.array([values[s, call, key][metric] for s in stories])
                for key in CONDITIONS}
        by_call['8-5'] = {key: by_call[8][key] - by_call[5][key] for key in CONDITIONS}
        for call, group in by_call.items():
            for key, arr in list(group.items()) + [('mask_minus_' + key, group['mask'] - group[key])
                                                   for key in CONDITIONS[1:]]:
                lo, hi = boot(arr, draws)
                out.append(dict(seed=seed, metric=metric, call=call, condition=key,
                                mean=arr.mean(), lo95=lo, hi95=hi, n_positive=int((arr>0).sum()), n=len(arr)))
                if metric == 'delta_ce':
                    print(seed, call, key, f'{arr.mean():+.6f} [{lo:+.6f},{hi:+.6f}]')
    return out


def run(seed, stories, tokens, cfg, draws):
    ts = time.monotonic()
    pt = checkpoint(seed)
    state = torch.load(pt, map_location='cpu', weights_only=True)
    assert state['step'] == 5000 and state['config']['variant'] == 'yoco'
    assert state['config']['seed'] == seed
    assert all(state['config'][k] == cfg[k] for k in ('validation_sha256','tokenizer_sha256','train_sha256'))
    m = LM('yoco').float().eval().requires_grad_(False)
    m.load_state_dict(state['model'], strict=True)
    del state
    print(seed, 'sha256', digest(pt), flush=True)
    rows = []
    for i in range(0, len(stories), 8):
        for call, condition, data in batch_run(m, tokens[i:i+8], i==0):
            for j, (ce, delta, kl, ratio) in enumerate(data):
                rows.append(dict(seed=seed, story=stories[i+j], call=call, condition=condition,
                                 ce=ce, delta_ce=delta, kl=kl, change_ratio=ratio))
        if i==0 or (i+8)%64 == 0:
            print(seed, i+8, 'stories', round(time.monotonic()-ts,1), 'seconds', flush=True)
    assert len(rows)==len(stories)*8
    if seed == 9:
        with (REFERENCE / 'probes/attention/attention_by_story.csv').open(encoding='utf-8-sig') as f:
            ref = {(r['story'], int(r['layer'])):r for r in csv.DictReader(f) if r['variant']=='yoco'}
        for k in ('ce', 'delta_ce', 'kl'):
            err = max(abs(r[k]-float(ref[r['story'],r['call']][k])) for r in rows if r['condition']=='mask')
            print('P0-2 max abs error', k, err)
            assert err < 5e-5
    writecsv(OUT, f'stories_s{seed}', rows)
    writecsv(OUT, f'summary_s{seed}', summary(rows, seed, stories, draws))


if __name__ == '__main__':
    data = ROOT / 'corpus'
    cfg = json.loads((data / 'meta.json').read_text(encoding='utf-8-sig'))
    stories, tokens = heldout(data, cfg, 'cpu')
    draws = resamples(stories)
    for seed in (list(map(int, sys.argv[1:])) or [9,19,29]):
        run(seed, stories, tokens, cfg, draws)
