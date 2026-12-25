"""Gate 2: activation Gram matrices and exact empirical rate-distortion stats per layer."""
import argparse, gc, math, time
from collections import OrderedDict
import torch
from rdq_common import MODELS, load, backbone_linears, wt2_ids
from rdq_quant import BITS, GROUP, quantize

C = math.pi * math.e / 6
ap = argparse.ArgumentParser(); ap.add_argument("model", choices=list(MODELS)); ap.add_argument("--n", type=int, default=128)
ap.add_argument("--bs", type=int, default=8); a = ap.parse_args()
SEQ = 2048
torch.set_grad_enabled(False)
T0 = time.time()
model, tok = load(a.model)
ids = wt2_ids(tok, "train")[: a.n * SEQ].view(a.n, SEQ)      # first n contiguous chunks, no BOS
lin = backbone_linears(model); mods = {n: m for n, m, _ in lin}
print("layers", len(lin), "calib", tuple(ids.shape), flush=True)

# --- Gram matrices: X^T X in float32 on GPU per batch, accumulated in float32 on CPU ---
H, owner, tokens, held = {}, {}, {}, {}
def hook(name):
    def f(m, args):
        x = args[0]
        o = held.get("o")
        if o is not None and held["x"].data_ptr() == x.data_ptr() and held["x"].shape == x.shape:
            assert owner.setdefault(name, o) == o            # q/k/v/gate (or w1/w3) share one input
            return
        held["x"], held["o"] = x, name                       # keeping the reference makes data_ptr unique
        assert owner.setdefault(name, name) == name
        X = x.reshape(-1, x.shape[-1]).float()
        g = (X.T @ X).cpu()
        H[name] = g if name not in H else H[name].add_(g)
        tokens[name] = tokens.get(name, 0) + X.shape[0]
    return f
hs = [m.register_forward_pre_hook(hook(n)) for n, m, _ in lin]
for i in range(0, a.n, a.bs):
    held.clear()
    h = model.model(input_ids=ids[i:i + a.bs].cuda(), use_cache=False).last_hidden_state
    assert torch.isfinite(h).all(), f"non-finite hidden state in batch {i}"
for h in hs: h.remove()
held.clear()
assert all(t == a.n * SEQ for t in tokens.values()) and set(owner) == set(mods)
for n in H: H[n] /= tokens[n]
t_cal = time.time() - T0
print(f"calibration {t_cal:.1f}s, {len(H)} distinct Grams, {sum(h.numel() for h in H.values())*4/2**30:.1f} GiB", flush=True)

# --- Per-layer stats ---
layers, bad, last, Hg = OrderedDict(), [], None, None
for n, m, tag in lin:
    if owner[n] != last:
        Hg = H[owner[n]].cuda(); last = owner[n]
    W = m.weight.float(); d = W.double(); mu = d.mean(); v = ((d - mu) ** 2).mean(); k = (((d - mu) ** 4).mean() / v ** 2).item()
    npar, din = W.numel(), W.shape[1]
    w = (Hg.diagonal().double().sum() / din).item()
    r = dict(shape=tuple(W.shape), n_params=npar, tag=tag, model=a.model,
             sub_tag="gate_proj" if n.endswith("self_attn.gate_proj") else tag,
             w_sens=w, sigma2=v.item(), mean=mu.item(), kurtosis_raw=k, kurtosis_excess=k - 3.0,
             h_diag=Hg.diagonal().cpu().clone(), D={}, D_awq_grid={}, mse={}, hist={}, entropy={}, predicted_bennett_mse={})
    for b in BITS:
        q, s, What = quantize(W, b)
        E = What - W
        r["D"][b] = ((E @ Hg) * E).double().sum().item()
        r["mse"][b] = (E.double() ** 2).mean().item()
        cnt = torch.bincount((q.flatten() + 2 ** (b - 1)).long(), minlength=2 ** b)
        assert cnt.sum().item() == npar and cnt.numel() == 2 ** b
        p = cnt[cnt > 0].double() / npar
        r["hist"][b] = cnt.cpu(); r["entropy"][b] = -(p * p.log2()).sum().item()
        r["predicted_bennett_mse"][b] = npar * w * C * r["sigma2"] * 2.0 ** (-2 * b)
        E = quantize(W, b, conv="maxint")[2] - W
        r["D_awq_grid"][b] = ((E @ Hg) * E).double().sum().item()
    r["entropies"] = r["entropy"]
    vals = [w, r["sigma2"], k] + [x for f in ("D", "D_awq_grid", "mse", "entropy", "predicted_bennett_mse") for x in r[f].values()]
    if not (all(math.isfinite(x) for x in vals) and torch.isfinite(Hg).all() and torch.isfinite(W).all()) or min(r["D"].values()) <= 0:
        bad.append(n)
    layers[n] = r
t_stats = time.time() - T0 - t_cal

# --- Independent check: rerun calibration and measure mean ||(W_hat - W) x||^2 directly ---
pick = {}
for n, r in layers.items(): pick.setdefault(r["sub_tag"], n)
pick["last_mlp_down"] = [n for n in layers if n.endswith(("w2", "down_proj"))][-1]
Es = {(n, b): (quantize(mods[n].weight, b)[2] - mods[n].weight.float()) for n in pick.values() for b in (2, 4)}
acc = {k: 0.0 for k in Es}
def chk(name):
    def f(m, args):
        X = args[0].reshape(-1, args[0].shape[-1]).float()
        for b in (2, 4): acc[(name, b)] += ((X @ Es[(name, b)].T).double() ** 2).sum().item()
    return f
hs = [mods[n].register_forward_pre_hook(chk(n)) for n in set(pick.values())]
for i in range(0, a.n, a.bs): model.model(input_ids=ids[i:i + a.bs].cuda(), use_cache=False)
for h in hs: h.remove()
check = {f"{n}@{b}": (acc[(n, b)] / (a.n * SEQ)) / layers[n]["D"][b] - 1 for n, b in Es}
print("direct/trace - 1:", {k: f"{v:+.1e}" for k, v in check.items()}, flush=True)

total = time.time() - T0
out = dict(meta=dict(model=MODELS[a.model], n_chunks=a.n, seq_len=SEQ, dataset="wikitext-2-raw-v1/train, first n contiguous chunks, no BOS",
                     bits=BITS, group=GROUP, quantizer="symmetric RTN, scale=max|w|/(2^(b-1)-0.5) in FP16, groups along d_in", bennett_c=C,
                     D_def="tr(E H E^T), H = X^T X / n_tokens", backbone_params=sum(r["n_params"] for r in layers.values()),
                     seconds=dict(calibration=t_cal, stats=t_stats, total=total), nonfinite_layers=bad, direct_check=check), layers=layers)
path = f"/workspace/ee127_rd_quant/artifacts/rd_stats_{a.model}.pt"
torch.save(out, path)
print("SAVED", path, "params", out["meta"]["backbone_params"], "bad", bad, f"calib {t_cal:.1f}s stats {t_stats:.1f}s total {total:.1f}s peakVRAM {torch.cuda.max_memory_allocated()/2**30:.1f}", flush=True)
