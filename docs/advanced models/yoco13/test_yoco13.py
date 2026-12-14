"""Offline CPU checks with random weights and synthetic tokens."""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "models"))
from models import build_model
from probe_depth import GrownYOCO, dense_loss


def test_yoco13():
    torch.manual_seed(9)
    torch.set_num_threads(3)
    model = GrownYOCO(build_model("yoco", 2048)).eval()
    ids = torch.randint(3, 32000, (1, 13))
    x, y = ids[:, :-1], ids[:, 1:]
    assert sum(p.numel() for p in model.parameters()) == 37_369_349
    with torch.no_grad():
        torch.testing.assert_close(model(x), model.base(x), atol=0, rtol=0)
        model.gates.fill_(0.01)
        reference = model(x)
        cache = {}
        first = model(x[:, :8], cache)
        rest = model(x[:, 8:], cache)
        assert len(cache) == 5
        assert all(k.size(2) == v.size(2) == x.size(1) for k, v in cache.values())
        torch.testing.assert_close(torch.cat([first, rest], 1), reference, atol=2e-4, rtol=2e-5)

    logits = model(x)
    teacher = torch.randn_like(logits, requires_grad=True)
    t = 2.0
    loss = dense_loss(logits, y, teacher, temperature=t, chunk=5)
    with torch.no_grad():
        ce = F.cross_entropy(logits[0], y[0])
        kl = F.kl_div((logits[0] / t).log_softmax(-1),
                      (teacher[0] / t).softmax(-1), reduction="batchmean")
        torch.testing.assert_close(loss, 0.5 * (ce + t**2 * kl))
    loss.backward()
    assert teacher.grad is None
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


if __name__ == "__main__":
    test_yoco13()
    print("OK: 37,369,349 parameters, zero-gate equivalence, 5 KV groups, dense loss and gradients")
