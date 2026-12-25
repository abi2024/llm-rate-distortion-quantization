"""Behavioural tag check: perturb position 0 at each operator's input, find the furthest output position that changes."""
import json, torch
from rdq_common import load, wt2_ids, LFM_TAG
model, tok = load("lfm3", dtype=torch.float32)
x = wt2_ids(tok)[:1024][None].cuda()
cap, hooks = {}, []
for i, l in enumerate(model.model.layers):
    op = l.conv if hasattr(l, "conv") and model.config.layer_types[i] == "conv" else l.self_attn
    hooks.append(op.register_forward_pre_hook(lambda m, a, k, i=i: cap.__setitem__(i, (m, a, dict(k))), with_kwargs=True))
first = lambda o: o[0] if isinstance(o, tuple) else o
rows = []
with torch.no_grad():
    model(input_ids=x, use_cache=False)
    for h in hooks: h.remove()
    for i, (m, a, k) in sorted(cap.items()):
        a = list(a); inkw = "hidden_states" in k
        h0 = k["hidden_states"] if inkw else a[0]
        h1 = h0.clone(); h1[:, 0] = -h1[:, 0] * 3
        def run(h):
            kk = dict(k); aa = list(a)
            if inkw: kk["hidden_states"] = h
            else: aa[0] = h
            return first(m(*aa, **kk))
        d = (run(h1) - run(h0)).abs().amax(-1)[0]
        rows.append((i, LFM_TAG[model.config.layer_types[i]], type(m).__name__, int(d.nonzero().max())))
for r in rows: print(*r)
json.dump(rows, open("../results/gate1_reach.json", "w"))
