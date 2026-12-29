"""Descriptive cross-pass cosine on the original, unmasked examples. No patching."""
from probe import ROOT, REFERENCE, OUT, LM, Q, F, torch, np, csv, json, heldout, writecsv, checkpoint


@torch.inference_mode()
def trace(m, tokens):
    pre, mid, post, gates, ups = [], [], [], [], []

    def save_to(dest):
        def hook(module, inputs, out):
            dest.append(out[:, -Q:].clone())
        return hook

    def save_input(module, inputs):
        pre.append(inputs[0][:, -Q:].clone())

    def save_mid(module, inputs):
        mid.append(inputs[0][:, -Q:].clone())

    hooks = []
    for layer in m.backbone.layers:
        hooks.extend([layer.register_forward_pre_hook(save_input),
                      layer.norm2.register_forward_pre_hook(save_mid),
                      layer.gate.register_forward_hook(save_to(gates)),
                      layer.up.register_forward_hook(save_to(ups))])
    for pair in m.backbone.second_norms:
        hooks.append(pair[1].register_forward_pre_hook(save_mid))
    try:
        cap = []
        m.backbone(m.embed(tokens[:, :-1]), capture=cap)
        post = [item[0][:, -Q:] for item in cap]
    finally:
        for hook in hooks:
            hook.remove()
    assert all(len(seq)==8 for seq in [pre, mid, post, gates, ups])
    def cos(a, b):
        return F.cosine_similarity(a, b, dim=-1).mean(1)
    for i in range(4):
        j = i + 4
        gate = [F.silu(gates[k]) for k in (i, j)]
        vals = dict(input=cos(pre[i], pre[j]), after_attn=cos(mid[i], mid[j]),
                    after_ffn=cos(post[i], post[j]), gate=cos(*gate), up=cos(ups[i], ups[j]),
                    attn_update=cos(mid[i]-pre[i], mid[j]-pre[j]),
                    ffn_update=cos(post[i]-mid[i], post[j]-mid[j]))
        for b in range(len(tokens)):
            yield b, j+1, {key:float(v[b]) for key, v in vals.items()}


def main():
    torch.set_num_threads(3)
    data = ROOT / 'corpus'
    cfg = json.loads((data / 'meta.json').read_text(encoding='utf-8-sig'))
    stories, tokens = heldout(data, cfg, 'cpu')
    with (REFERENCE / 'seed9/layers.csv').open(encoding='utf-8-sig') as f:
        ref = {(r['story'], int(r['layer'])):float(r['h_cos'])
               for r in csv.DictReader(f) if r['variant']=='yoco' and int(r['layer'])>4}
    out = []
    for seed in [9,19,29]:
        path = checkpoint(seed)
        s = torch.load(path, weights_only=True, map_location='cpu')
        assert s['config']['seed']==seed and s['step']==5000 and s['config']['variant']=='yoco'
        m = LM('yoco').float().eval().requires_grad_(False)
        m.load_state_dict(s['model'], strict=True)
        del s
        rows = []
        for k in range(0,len(stories),8):
            for b, j, vals in trace(m, tokens[k:k+8]):
                rows.append(dict(seed=seed, story=stories[k+b], call=j, **vals))
        if seed==9:
            err = max(abs(r['after_ffn']-ref[r['story'],r['call']]) for r in rows)
            print('max abs error vs original cosines', err)
            assert err < 5e-5
        writecsv(OUT, f'cosines_s{seed}', rows)
        for j in range(5,9):
            out.append(dict(seed=seed, calls=f'{j-4} vs {j}',
                            **{key:np.mean([r[key] for r in rows if r['call']==j]) for key in vals}))
            print(out[-1])
        writecsv(OUT, 'cosines', out)


if __name__ == '__main__':
    main()
