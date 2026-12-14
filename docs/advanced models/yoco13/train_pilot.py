"""Single-process Loop-YOCO continuation and dense distillation.

The default two updates test the training pipeline only. No weights are saved
unless --save is present. Every run writes to a new directory.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import torch
import torch.nn.functional as F
import compare_teachers as teachers
from probe_depth import GrownYOCO, dense_loss

HERE = Path(__file__).resolve().parent
TOKENIZER = 'bcd04f0eadf90287bd26e1a183ac487d8a141b09b06aecb7725bbdd343640f2e'
SEQ, OFFSET = 512, 32_768_000


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def options():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--project', type=Path, default=teachers.MODELS)
    for name in ('data-dir', 'student', 'standard', 'out'):
        p.add_argument('--' + name, type=Path)
    p.add_argument('--weights', type=Path, default=HERE / 'stories110M.bin')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cuda')
    p.add_argument('--teacher', choices=['stories110M', 'standard', 'none'], default='stories110M')
    p.add_argument('--depth', type=int, choices=[8, 13], default=13)
    p.add_argument('--steps', type=int, default=2)
    p.add_argument('--accum', type=int, default=1)
    p.add_argument('--eval-blocks', type=int, default=2)
    p.add_argument('--lr', type=float, default=3e-5)
    p.add_argument('--alpha', type=float, default=0.5)
    p.add_argument('--temperature', type=float, default=1.0)
    p.add_argument('--seed', type=int, default=9)
    p.add_argument('--save', action='store_true', help='save final student weights only')
    a = p.parse_args()
    if min(a.steps, a.accum, a.eval_blocks) < 1 or not 0 <= a.alpha <= 1:
        p.error('steps, accum, eval-blocks must be positive and alpha in [0,1]')
    if not all(math.isfinite(v) and v > 0 for v in (a.lr, a.temperature)):
        p.error('lr and temperature must be positive and finite')
    if int(os.environ.get('WORLD_SIZE', '1')) != 1:
        p.error('single GPU only. Use python, not multi-process torchrun')
    if a.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA unavailable. Use a CUDA build or pass --device cpu')
    a.project = a.project.resolve()
    a.student = a.student or a.project / 'runs_shared68/yoco/best.pt'
    a.standard = a.standard or a.project / 'runs_shared68/standard/best.pt'
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    a.out = a.out or HERE / 'runs_yoco13' / f'{stamp}_d{a.depth}_{a.teacher}'
    if a.out.exists():
        p.error(f'output already exists, choose a new --out: {a.out}')
    return a


def load_q9(path, mode):
    from models import build_model
    state = torch.load(path, map_location='cpu', weights_only=True)
    c = state['config']
    if (c['mode'], state['step'], c['seq'], c['tokenizer_sha256']) != (mode, 1000, SEQ, TOKENIZER):
        raise ValueError(f'Expected Q9 {mode} at step 1000 with matching tokenizer: {path}')
    offset = state['step'] * c['seq'] * c['batch'] * c['world'] * c['accum']
    if offset != OFFSET:
        raise ValueError(f'Unexpected consumed tokens: {offset}')
    net = build_model(mode, c['ffn_dim'])
    net.load_state_dict(state['model'], strict=True)
    return net, c


def load_data(a, c):
    paths = [a.data_dir] if a.data_dir else [a.project / 'data', a.project / 'data_server',
                                              *sorted(a.project.glob('*/meta.json'))]
    errors = []
    for d in dict.fromkeys(p.parent if p.name == 'meta.json' else p for p in paths):
        if not (d / 'meta.json').is_file():
            continue
        try:
            meta = json.loads((d / 'meta.json').read_text(encoding='utf-8'))
            if (meta['dtype'], meta['vocab_size'], meta['eos_id'], meta['tokenizer_sha256']) != (
                    '<u2', 32000, 2, TOKENIZER):
                raise ValueError('incompatible vocabulary, EOS or data format')
            streams = []
            for name in ('train', 'validation'):
                key, path = name + '_sha256', d / (name + '.bin')
                if meta[key] != c[key] or path.stat().st_size != meta[name + '_tokens'] * 2 or sha(path) != c[key]:
                    raise ValueError(f'{name} hash or size mismatch')
                streams.append(np.memmap(path, dtype='<u2', mode='r'))
            a.data_dir = d.resolve()
            return streams
        except (ValueError, KeyError, OSError) as exc:
            errors.append(f'{d}: {exc}')
    raise ValueError('No matching train.bin and validation.bin. Check --data-dir. ' + ' | '.join(errors))


def get_teacher(a, c):
    if a.teacher == 'none':
        return None
    if a.teacher == 'standard':
        net, cfg = load_q9(a.standard, 'standard')
        if any(c[k] != cfg[k] for k in ('train_sha256', 'validation_sha256')):
            raise ValueError('Teacher and student dataset mismatch')
        return net.requires_grad_(False).eval().to(a.device)
    if not hasattr(hashlib, 'file_digest'):  # Python 3.10
        teachers.digest = sha
    net = teachers.Stories110M(a.weights)
    for key, v in vars(net).items():
        if torch.is_tensor(v):
            setattr(net, key, v.detach().to(a.device))

    def aligned(x):
        z = net(teachers.swap_boundaries(x))
        z[..., [1, 2]] = z[..., [2, 1]]
        return z
    return aligned


def batch(stream, start, device):
    ids = torch.from_numpy(stream[start:start + SEQ + 1].astype(np.int64)).to(device)[None]
    return ids[:, :-1], ids[:, 1:]


def main():
    a = options()
    if not (a.project / 'models.py').is_file() or sha(a.project / 'tokenizer.json') != TOKENIZER:
        raise ValueError('Check --project. Expected models/ with models.py and tokenizer.json')
    sys.path.insert(0, str(a.project))
    torch.manual_seed(a.seed)
    torch.set_num_threads(4)
    gpu = a.device == 'cuda'
    bf16 = gpu and torch.cuda.is_bf16_supported()
    base, cfg = load_q9(a.student, 'yoco')
    train, valid = load_data(a, cfg)
    end = OFFSET + a.steps * a.accum * SEQ
    available = (len(valid) - 1) // SEQ
    if end >= len(train) or a.eval_blocks > available - 16:
        raise ValueError('Requested more training or validation data than available')
    blocks = np.linspace(16, available - 1, a.eval_blocks, dtype=int).tolist()
    if a.teacher == 'stories110M' and (train[OFFSET:end+1] == 1).any():
        raise ValueError('Unexpected BOS in Q9 training slice, cannot map EOS to teacher BOS')
    student = GrownYOCO(base) if a.depth == 13 else base
    if a.depth == 13:
        with torch.no_grad():
            student.gates.fill_(0.01)
    student.to(a.device)
    teacher = get_teacher(a, cfg)
    opt = torch.optim.AdamW(student.parameters(), lr=a.lr, foreach=False)
    config = dict(vars(a), source_config=cfg, train_offset=OFFSET, end_offset=end,
                  validation_blocks=blocks, params=sum(p.numel() for p in student.parameters()),
                  precision='bf16' if bf16 else 'fp32', torch_version=torch.__version__,
                  device_name=torch.cuda.get_device_name() if gpu else 'cpu',
                  teacher_sha256=teachers.SHA if a.teacher == 'stories110M' else
                  (sha(a.standard) if a.teacher == 'standard' else None), student_sha256=sha(a.student))
    config = json.loads(json.dumps(config, default=str))
    a.out.mkdir(parents=True, exist_ok=False)
    (a.out / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    print(f'{a.out} | {a.device} | d{a.depth} | {a.teacher} | train offsets {OFFSET}:{end}', flush=True)

    def record(row):
        line = json.dumps(row, allow_nan=False)
        print(line, flush=True)
        with (a.out / 'metrics.jsonl').open('a', encoding='utf-8') as f:
            f.write(line + '\n')

    @torch.no_grad()
    def evaluate(step):
        student.eval()
        losses = []
        for i in blocks:
            x, y = batch(valid, i * SEQ, a.device)
            with torch.autocast(a.device, dtype=torch.bfloat16, enabled=bf16):
                logits = student(x)
            losses.append(F.cross_entropy(logits.float()[0], y[0]))
            del logits
        ce = torch.stack(losses).mean().item()
        record(dict(phase='validation', step=step, val_tokens=SEQ * len(blocks),
                    val_ce=ce, val_ppl=math.exp(ce)))
        student.train()
        return ce

    evaluate(0)
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    for step in range(1, a.steps + 1):
        if gpu:
            torch.cuda.synchronize()
        tick = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        total = torch.zeros((), device=a.device)
        for j in range(a.accum):
            offset = OFFSET + ((step - 1) * a.accum + j) * SEQ
            x, y = batch(train, offset, a.device)
            # Keep frozen teacher FP32, outside the student's autocast and autograd.
            with torch.no_grad():
                target = teacher(x) if teacher is not None else None
            with torch.autocast(a.device, dtype=torch.bfloat16, enabled=bf16):
                logits = student(x)
            loss = (F.cross_entropy(logits.float()[0], y[0]) if target is None else
                    dense_loss(logits, y, target, alpha=a.alpha, temperature=a.temperature))
            total += loss.detach() / a.accum
            (loss / a.accum).backward()
            del logits, target, loss
        if not torch.isfinite(total) or any(p.grad is None for p in student.parameters()):
            raise RuntimeError('Nonfinite loss or missing gradients')
        grad = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if gpu:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - tick
        record(dict(phase='train', step=step, new_tokens=step * a.accum * SEQ,
                    loss=total.item(), grad_norm=grad.item(), tokens_per_s=a.accum * SEQ / elapsed,
                    peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20 if gpu else None,
                    gates=student.gates.detach().tolist() if a.depth == 13 else None))
    ce = evaluate(a.steps)
    if a.save:
        with (a.out / 'student.pt').open('xb') as f:
            torch.save(dict(model=student.state_dict(), config=config, pilot_steps=a.steps, val_ce=ce), f)
    print('PILOT OK', flush=True)


if __name__ == '__main__':
    main()
