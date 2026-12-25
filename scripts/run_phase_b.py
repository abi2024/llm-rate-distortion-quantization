"""Phase B sweeps with the Fisher/KL objective. Tasks: entropy (B1), hadamard (B2)."""
import argparse, json, math, multiprocessing as mp, os, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from run_rd_sweep import BITS, ROOT, bisect, huffman_lengths, lagr, rans_job, rate, rwf

C = math.pi * math.e / 6


def entropy_lagr(L, R):
    """argmin_b D^KL(b) + lambda n H(b), with lambda bisected so the param-weighted Shannon entropy is the largest <= R."""
    P = sum(r["n_params"] for r in L.values())
    def f(t):
        lam = math.exp(t); return {n: min(BITS, key=lambda b: (r["D"][b] + lam * r["n_params"] * r["entropies"][b], b)) for n, r in L.items()}
    def hr(b): return sum(L[n]["n_params"] * L[n]["entropies"][b[n]] for n in L) / P
    lo, hi = -80, 40; assert hr(f(hi)) <= R <= hr(f(lo))
    for _ in range(200):
        mid = (lo + hi) / 2
        if hr(f(mid)) <= R: hi = mid
        else: lo = mid
    return f(hi), hi


def main():
    import torch
    from rdq_common import MODELS, backbone_linears, load, ppl, wt2_ids
    from rdq_quant import GROUP, quantize
    ap = argparse.ArgumentParser(); ap.add_argument("task", choices=["entropy", "hadamard"]); ap.add_argument("model"); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
    torch.set_grad_enabled(False); T0 = time.time(); chunks = 2 if a.smoke else 64; sm = "_smoke" if a.smoke else ""
    tmp = f"/tmp/rdq_{a.task}"; os.makedirs(tmp, exist_ok=True)
    S = torch.load(f"{ROOT}/artifacts/rd_stats_{a.model}_fisher.pt", weights_only=False); L = S["layers"]
    model, tok = load(a.model); lin = backbone_linears(model); assert [n for n, _, _ in lin] == list(L)
    orig = {n: m.weight.data.clone() for n, m, _ in lin}; P = sum(r["n_params"] for r in L.values())
    h = torch.ones(1, 1, device="cuda")
    while h.shape[0] < GROUP: h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    Q = h / math.sqrt(GROUP); assert torch.allclose(Q @ Q, torch.eye(GROUP, device="cuda"), atol=1e-5)   # symmetric, so Q is its own inverse
    had = a.task == "hadamard"
    def rot(W): return (W.float().view(W.shape[0], -1, GROUP) @ Q).view_as(W) if had else W.float()
    def kurt(W):
        d = W.double(); z = d - d.mean(); g = d.view(-1, GROUP); g = g - g.mean(1, keepdim=True); v = (g ** 2).mean(1)
        ok = v > 0; return ((z ** 4).mean() / (z ** 2).mean() ** 2).item(), ((g[ok] ** 4).mean(1) / v[ok] ** 2).median().item(), (z ** 2).mean().item()
    meta = dict(model=MODELS[a.model], task=a.task, objective=S["meta"]["objective"], quantizer=S["meta"]["quantizer"], chunks=chunks, seq_len=2048, backbone_params=P)

    if had:   # rebuild H, then measure D^KL of the rotated quantizer in the original basis: E = (Q_b(WQ) - WQ) Q^T
        ids = wt2_ids(tok, "train")[: 128 * 2048].view(128, 2048); nh = 8 if a.smoke else 128; H, owner, held = {}, {}, {}
        def pre(name):
            def f(m, args):
                x = args[0]
                if held.get("o") and held["x"].data_ptr() == x.data_ptr() and held["x"].shape == x.shape: owner[name] = held["o"]; return
                held["x"], held["o"] = x, name; owner[name] = name
                X = x.reshape(-1, x.shape[-1]).float(); g = (X.T @ X).cpu(); H[name] = H[name].add_(g) if name in H else g
            return f
        hs = [m.register_forward_pre_hook(pre(n)) for n, m, _ in lin]
        for i in range(0, nh, 8): held.clear(); model.model(input_ids=ids[i:i + 8].cuda(), use_cache=False)
        for x in hs: x.remove()
        held.clear(); new = {}
        for n, r in L.items():
            Hg = (H[owner[n]] / (nh * 2048)).cuda(); F = r["fisher"].double().cuda(); W = orig[n]; WQ = rot(W); q = dict(r)
            q["kurtosis_raw_before"], q["kurtosis_group_before"], _ = kurt(W); q["kurtosis_raw"], q["kurtosis_group"], q["sigma2"] = kurt(WQ); q["kurtosis_excess"] = q["kurtosis_raw"] - 3
            q["D"], q["D_fisher_unrotated"], q["hist"], q["entropies"] = {}, r["D"], {}, {}
            for b in BITS:
                s, _, Wh = quantize(WQ, b); E = rot(Wh - WQ); q["D"][b] = 0.5 * (F * ((E @ Hg) * E).double().sum(1)).sum().item()
                c = torch.bincount((s.flatten() + 2 ** (b - 1)).long(), minlength=2 ** b); p = c[c > 0].double() / c.sum()
                q["hist"][b] = c.cpu(); q["entropies"][b] = -(p * p.log2()).sum().item(); assert math.isfinite(q["D"][b]) and q["D"][b] > 0
            q["entropy"] = q["entropies"]; q["predicted_bennett_kl"] = {b: r["n_params"] * r["w_sens"] * C * q["sigma2"] * 2.0 ** (-2 * b) for b in BITS}
            new[n] = q
        del H; L = new
        if not a.smoke: torch.save(dict(meta=dict(S["meta"], transform="block-diagonal Walsh-Hadamard, block 128, along d_in"), layers=L), f"{ROOT}/artifacts/rd_stats_{a.model}_hadamard.pt")
        def summ(rs, k): v = sorted(r[k] for r in rs); return [v[0], float(np.median(v)), v[-1]]
        g = {"ALL": list(L.values())}
        for n, r in L.items(): g.setdefault(r["sub_tag"], []).append(r); (g.setdefault("conv.out_proj", []).append(r) if n.endswith("conv.out_proj") else None)
        meta["kurtosis_min_med_max"] = {k: {x: summ(v, x) for x in ("kurtosis_raw_before", "kurtosis_raw", "kurtosis_group_before", "kurtosis_group")} for k, v in g.items()}
        meta["D_ratio_rotated_over_plain"] = {b: sum(r["D"][b] for r in L.values()) / sum(r["D_fisher_unrotated"][b] for r in L.values()) for b in BITS}
        for k, v in meta["kurtosis_min_med_max"].items(): print("KURT", a.model, k, {x: [round(z, 2) for z in y] for x, y in v.items()})
        print("DRATIO", a.model, {b: round(v, 3) for b, v in meta["D_ratio_rotated_over_plain"].items()}, flush=True)

    c4 = tok("\n\n".join(json.load(open(f"{ROOT}/artifacts/c4_val_text.json"))), return_tensors="pt").input_ids[0]; data = {"wt2": wt2_ids(tok), "c4": c4}
    pool = ProcessPoolExecutor(8, mp_context=mp.get_context("spawn")); runs, cache, stat = {}, {}, dict(layers=0, weights=0)
    out = f"{ROOT}/artifacts/results_{a.model}_{'entropy_rd' if a.task == 'entropy' else 'hadamard'}{sm}.json"
    names = list(L)[:3] if a.smoke else list(L)

    def code(bits):
        futs = []
        for n in names:
            b = bits[n]
            if (n, b) in cache: continue
            q, _, _ = quantize(rot(orig[n]), b); cnt = torch.bincount((q.flatten() + 2 ** (b - 1)).long(), minlength=2 ** b).cpu().numpy(); assert (cnt == L[n]["hist"][b].numpy()).all()
            p = f"{tmp}/{a.model}_{n}_{b}.npy"; np.save(p, q.flatten().to(torch.int8).cpu().numpy()); futs.append((n, b, cnt, pool.submit(rans_job, p, cnt, b)))
            if len(futs) % 32 == 0: futs[-24][3].result()
        for n, b, cnt, f in futs:
            z, m = f.result(); assert m == L[n]["n_params"]; stat["layers"] += 1; stat["weights"] += m; tb = 2 ** b
            cache[(n, b)] = dict(rans=z + 16 * tb, huff=sum(int(c) * l for c, l in zip(cnt, huffman_lengths(cnt))) + 8 * tb, shan=L[n]["entropies"][b] * m + 16 * tb)

    def evaluate(run_id, bits, **extra):
        t = time.time(); r = dict(run_id=run_id, **extra)
        for n, m, _ in lin: m.weight.data.copy_(orig[n] if bits is None else rot(rot(orig[n]) if bits == "identity" else quantize(rot(orig[n]), bits[n])[2]))
        for k, ids in data.items(): r[f"{k}_ppl"], bad = ppl(model, ids, chunks); assert bad == 0
        if isinstance(bits, dict):
            code(bits); p = sum(L[n]["n_params"] for n in names); r["fixed_eff_bpp"] = rate(bits, L) + 0.125
            for k, c in (("huffman", "huff"), ("rans", "rans"), ("shannon", "shan")): r[f"{k}_eff_bpp"] = sum(cache[(n, bits[n])][c] for n in names) / p + 0.125
            r["entropy_rate"] = sum(L[n]["entropies"][bits[n]] * L[n]["n_params"] for n in L) / P; r["total_D"] = sum(L[n]["D"][bits[n]] for n in L); g = {}
            for n, x in L.items(): e = g.setdefault(x["sub_tag"], [0, 0]); e[0] += bits[n] * x["n_params"]; e[1] += x["n_params"]
            r["avg_bits_by_op"] = {k: v[0] / v[1] for k, v in g.items()}; r["bits"] = bits
        if runs: r["wt2_ratio"] = r["wt2_ppl"] / runs["fp16"]["wt2_ppl"]; r["c4_ratio"] = r["c4_ppl"] / runs["fp16"]["c4_ppl"]
        runs[run_id] = r; json.dump(dict(meta=meta, rans_verified=stat, runs=runs), open(out + ".tmp", "w"), indent=1); os.replace(out + ".tmp", out)
        print("RUN", a.task, a.model, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ("bits", "avg_bits_by_op")}), f"{time.time()-t:.1f}s", flush=True)

    evaluate("fp16", None)
    if a.task == "entropy":
        for R in (2.5, 3.0, 3.5): b, t = entropy_lagr(L, R); evaluate(f"entropy_rd_{R}", b, target_entropy=R, log_lambda=t)
    else:
        evaluate("hadamard_identity_check", "identity")
        for b in (3, 4): evaluate(f"uniform_{b}", {n: b for n in L})
        for R in (2.5, 3.0, 3.5, 4.0):
            b, t = rwf(L, R); evaluate(f"gaussian_rwf_{R}", b, target=R, log_theta=t)
            b, t = lagr(L, R); evaluate(f"empirical_rd_{R}", b, target=R, log_lambda=t)
    pool.shutdown(); print("TASK_DONE", a.task, a.model, "rANS full-layer round trips", stat, f"{time.time()-T0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
