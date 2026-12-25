"""Gate 3B: per-output-channel empirical Fisher and Fisher/KL distortion D_l^KL(b) = 0.5 sum_j F_lj (E H E^T)_jj."""
import argparse, gc, json, math, time
from collections import OrderedDict
import torch, torch.nn.functional as Fn
from rdq_common import MODELS, load, backbone_linears, wt2_ids
from rdq_quant import BITS, quantize

C = math.pi * math.e / 6; ROOT = "/workspace/ee127_rd_quant"; T = 2048
ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--nh", type=int, default=128); ap.add_argument("--nf", type=int, default=64)
ap.add_argument("--nj", type=int, default=32); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
if a.smoke: a.nh, a.nf, a.nj = 8, 2, 1
t0 = time.time()
S = torch.load(f"{ROOT}/artifacts/rd_stats_{a.model}.pt", weights_only=False); L = S["layers"]; assert "0.5" in S["meta"]["quantizer"]

# 1) Rebuild H exactly as in collect_rd_stats.py (FP16 forward, float32 X^T X) and keep only diag(E H E^T)
model, tok = load(a.model); ids = wt2_ids(tok, "train")[: 128 * T].view(128, T); lin = backbone_linears(model); assert [n for n, _, _ in lin] == list(L)
H, owner, held = {}, {}, {}
def pre(name):
    def f(m, args):
        x = args[0]
        if held.get("o") and held["x"].data_ptr() == x.data_ptr() and held["x"].shape == x.shape: owner[name] = held["o"]; return
        held["x"], held["o"] = x, name; owner[name] = name
        X = x.reshape(-1, x.shape[-1]).float(); g = (X.T @ X).cpu(); H[name] = H[name].add_(g) if name in H else g
    return f
with torch.no_grad():
    hs = [m.register_forward_pre_hook(pre(n)) for n, m, _ in lin]
    for i in range(0, a.nh, 8): held.clear(); model.model(input_ids=ids[i:i + 8].cuda(), use_cache=False)
    for h in hs: h.remove()
    held.clear(); chan, worst = {}, 0.0
    for n, m, _ in lin:
        Hg = (H[owner[n]] / (a.nh * T)).cuda(); W = m.weight.float()
        for b in BITS:
            E = quantize(W, b)[2] - W; v = ((E @ Hg) * E).double().sum(1).cpu(); chan[(n, b)] = v
            worst = max(worst, abs(v.sum().item() / L[n]["D"][b] - 1))
print(f"H rebuilt; worst relative difference from saved D_l(b): {worst:.2e}  {time.time()-t0:.0f}s", flush=True)
assert a.smoke or worst < 1e-3
del model, H; gc.collect(); torch.cuda.empty_cache()

# 2) Fisher in float32 (FP16 gradients would underflow). Weights frozen; only the embedding output requires grad.
model, _ = load(a.model, dtype=torch.float32); model.requires_grad_(False)
if a.model == "qwen3":                                              # does not fit in 24 GB otherwise; no dropout, so train() only enables checkpointing
    assert not getattr(model.config, "attention_dropout", 0)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False)); model.train()
lin = backbone_linears(model)
model.get_input_embeddings().register_forward_hook(lambda m, i, o: o.requires_grad_(True))
Fs = {n: torch.zeros(m.out_features, dtype=torch.float64, device="cuda") for n, m, _ in lin}
J = {n: {k: {b: 0.0 for b in BITS} for k in ("joint_diag", "joint_full")} for n in Fs}; Xs, state = {}, dict(joint=False, fired=0)
def fwd(name):
    def f(m, args):
        if state["joint"]: Xs[name] = args[0].detach().half()
    return f
def bwd(name, m):
    @torch.no_grad()
    def f(mod, gi, go):
        g = go[0][0].float() * (T - 1); state["fired"] += 1           # undo mean reduction
        assert g.shape == (T, m.out_features)
        Fs[name] += (g.double() ** 2).sum(0)
        if state["joint"]:                                              # diagnostics: no F/H independence assumption
            X = Xs.pop(name)[0].float()
            for b in BITS:
                e = X @ (quantize(m.weight, b)[2] - m.weight).T; ge = g * e
                J[name]["joint_diag"][b] += (ge.double() ** 2).sum().item(); J[name]["joint_full"][b] += (ge.double().sum(1) ** 2).sum().item()
    return f
for n, m, _ in lin: m.register_forward_pre_hook(fwd(n)); m.register_full_backward_hook(bwd(n, m))
losses = []; t1 = time.time()
for i in range(a.nf):
    state["joint"] = i < a.nj; x = ids[i][None].cuda()
    lg = model(input_ids=x, use_cache=False).logits[0, :-1]
    loss = Fn.cross_entropy(lg.float(), x[0, 1:]); loss.backward(); losses.append(loss.item()); del lg, loss
    if i == 0: print(f"first chunk {time.time()-t1:.1f}s peak VRAM {torch.cuda.max_memory_allocated()/2**30:.1f} GiB, hooks fired {state['fired']}/{len(lin)}", flush=True)
assert state["fired"] == a.nf * len(lin) and all(p.grad is None for p in model.parameters())

# 3) KL distortion
out = OrderedDict(); bad = []
for n, r in L.items():
    F = (Fs[n] / (a.nf * T)).cpu(); q = dict(r); w = 0.5 * F.mean().item() * r["w_sens"]
    q.update(fisher=F.float(), D_local=r["D"], w_local=r["w_sens"], w_sens=w, D={b: 0.5 * (F * chan[(n, b)]).sum().item() for b in BITS},
             predicted_bennett_kl={b: r["n_params"] * w * C * r["sigma2"] * 2.0 ** (-2 * b) for b in BITS},
             **{"D_" + k: {b: 0.5 * v / (a.nj * T) for b, v in J[n][k].items()} for k in J[n]})
    if not (torch.isfinite(F).all() and F.max() > 0 and all(math.isfinite(z) and z > 0 for k in ("D", "D_joint_diag", "D_joint_full") for z in q[k].values())): bad.append(n)
    out[n] = q
print("nonfinite or zero layers:", bad, "| mean calib loss", sum(losses) / len(losses))
if not a.smoke:
    assert not bad
    torch.save(dict(meta=dict(S["meta"], objective="0.5 sum_j F_j (E H E^T)_jj, F = mean_t (dL_sum/dy)^2, nats/token", fisher_chunks=a.nf, joint_chunks=a.nj, seconds_fisher=time.time() - t0), layers=out), f"{ROOT}/artifacts/rd_stats_{a.model}_fisher.pt")
base = json.load(open(f"{ROOT}/results/results_{a.model}.json"))["runs"]; san = {}
for b in (3, 4):
    d = math.log(base[f"uniform_{b}"]["wt2_ppl"] / base["fp16"]["wt2_ppl"]); s = {k: sum(r[k][b] for r in out.values()) for k in ("D", "D_joint_diag", "D_joint_full")}
    san[b] = dict(measured_dNLL=d, **s); print("SANITY", a.model, f"uniform_{b}", {k: round(v, 4) for k, v in san[b].items()})
top = sorted(out.items(), key=lambda t: -t[1]["D"][3])[:5]; print("TOP", a.model, [(n, round(r["D"][3], 3), round(r["D_joint_diag"][3], 3)) for n, r in top])
if not a.smoke: json.dump(san, open(f"{ROOT}/results/sanity_fisher_{a.model}.json", "w"), indent=1)
print("FISHER_DONE", a.model, f"{time.time()-t0:.0f}s", flush=True)
