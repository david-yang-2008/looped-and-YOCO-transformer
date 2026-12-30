"""Two passes of ABCD. Double-use first-pass KV unless explicitly tested in F."""
import copy
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from replay import LM, WINDOW

@dataclass(frozen=True)
class Design:
    window: str = ""
    split: str = ""
    fresh: str = ""

ARMS = {
    'R': Design(),
    'W': Design('AB'),
    'S': Design('', 'AB'),
    'WS': Design('AB', 'AB'),
    'D': Design('AB', 'CD'),
    'C': Design('CD'),
    'F': Design('AB', 'AB', 'AB'),
}

def slots(arm, length):
    cfg = ARMS[arm]
    return sum(min(length, WINDOW) if l in cfg.window else length
               for l in 'ABCD'+cfg.fresh)

def kv_bytes(arm, length=512, dim=512, batch=1, element_size=2):
    return 2 * dim * batch * slots(arm, length) * element_size

class Model(LM):
    def __init__(self, arm, dim=512, heads=8, ffn=2048, vocab=32000):
        # Initialize the original model first. Deep-copying consumes no RNG.
        super().__init__('replay', dim, heads, ffn, vocab)
        self.arm, self.design = arm, ARMS[arm]
        self.private = nn.ModuleDict({
            name:copy.deepcopy(self.backbone.layers['ABCD'.index(name)].wo)
            for name in self.design.split
        })
        self.kv_groups = self.backbone.kv_groups = 4+len(self.design.fresh)
        self.writers = 'ABCD'+self.design.fresh
        self.anchor = next(i for i,n in enumerate('ABCD') if n not in self.design.window)

    def forward(self, ids, cache=None, capture=None):
        if ids.ndim != 2 or ids.shape[1] == 0:
            raise ValueError("Expected [batch, positive length]")
        if cache is not None and (not isinstance(cache,dict) or torch.is_grad_enabled()):
            raise ValueError("Pass a dictionary inside inference_mode for incremental decoding")
        x = self.embed(ids)
        offset = 0
        if cache:
            if set(cache) != set(range(self.kv_groups)):
                raise ValueError("Wrong cache groups")
            offset = cache[self.anchor][0].shape[-2]
            for j, name in enumerate(self.writers):
                n = min(WINDOW,offset) if name in self.design.window else offset
                expect = (len(ids),self.heads,n,self.dim//self.heads)
                if len(cache[j])!=2 or any(t.shape != expect for t in cache[j]):
                    raise ValueError("Cache shape disagrees with the global sequence length")
        d = self.dim//self.heads
        pos = torch.arange(offset, offset+x.size(1), device=x.device)
        dtype = torch.float64 if x.dtype==torch.float64 else torch.float32
        even = torch.arange(0,d,2,device=x.device,dtype=dtype)
        angle = pos[:,None]*(10000.0**(-even/d))
        angles = angle.cos(), angle.sin()
        writes = {}
        for step in range(8):
            i, second = step%4, step>=4
            name = 'ABCD'[i]
            read = second and name not in self.design.fresh
            group = i if not second or read else 4+self.design.fresh.index(name)
            layer = self.backbone.layers[i]
            x,q,k,v = layer(
                x, angles, past=cache[group] if cache and not read else None,
                shared=writes[i] if read else None,
                norms=self.backbone.second_norms[i] if second else None,
                local=name in self.design.window, cutoff=0,
                outproj=self.private[name] if second and name in self.private else None)
            if not read:
                writes[group]=(k,v)
            if capture is not None:
                capture.append((x,q,k,v))
        # Finish all reads for the chunk before evicting history. Clone the slice
        # so the small tensor cannot retain a large backing allocation.
        if cache is not None:
            for j, name in enumerate(self.writers):
                cache[j] = tuple(t[:,:,-WINDOW:,:].clone(memory_format=torch.contiguous_format)
                                 for t in writes[j]) if name in self.design.window else writes[j]
        return F.linear(self.norm(x),self.embed.weight)

