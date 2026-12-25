"""Gate 2 report, computed only from the saved .pt files."""
import json, math, statistics as st, torch
out = {}
def scan(x, path=""):
    n = b = 0
    if isinstance(x, dict):
        for k, v in x.items(): i, j = scan(v, f"{path}/{k}"); n += i; b += j
    elif torch.is_tensor(x): n, b = x.numel(), int((~torch.isfinite(x.double())).sum())
    elif isinstance(x, float): n, b = 1, int(not math.isfinite(x))
    return n, b
for m in ("qwen3", "lfm3"):
    d = torch.load(f"/workspace/ee127_rd_quant/artifacts/rd_stats_{m}.pt", weights_only=False); L = d["layers"]; M = d["meta"]
    n, bad = scan(L)
    print("=====", m, "layers", len(L), "params", M["backbone_params"], "values scanned", n, "nonfinite", bad, "secs", {k: round(v, 1) for k, v in M["seconds"].items()})
    groups = {"ALL": list(L.values())}
    for r in L.values(): groups.setdefault(r["sub_tag"], []).append(r)
    for g, rs in groups.items():
        k = sorted(r["kurtosis_raw"] for r in rs); P = sum(r["n_params"] for r in rs)
        ratio = {b: st.median(r["D"][b] / r["predicted_bennett_mse"][b] for r in rs) for b in (2, 3, 4, 8)}
        alt = {b: sum(r["D_gptq_grid"][b] for r in rs) / sum(r["D"][b] for r in rs) for b in (2, 3, 4)}
        Hs = {b: sum(r["entropy"][b] * r["n_params"] for r in rs) / P for b in (2, 3, 4, 8)}
        row = dict(n=len(rs), params=P, raw_min=k[0], raw_med=st.median(k), raw_max=k[-1], gt10=sum(x > 10 for x in k), D_over_bennett_med=ratio, gptq_over_maxint=alt, entropy=Hs, w_med=st.median(r["w_sens"] for r in rs), w_max=max(r["w_sens"] for r in rs))
        out[f"{m}/{g}"] = row
        f = lambda z: {a: float(f"{c:.4g}") for a, c in z.items()}
        print(f"{g:12s} n={len(rs):3d} P={P} K raw min/med/max {k[0]:.3f} {row['raw_med']:.3f} {k[-1]:.3f} >10:{row['gt10']} | D/Bennett {f(ratio)} | gptq/maxint {f(alt)} | H {f(Hs)} | w med {row['w_med']:.3g} max {row['w_max']:.3g}")
    top = sorted(L.items(), key=lambda t: -t[1]["kurtosis_raw"])[:6]; print("top K:", [(a, round(r["kurtosis_raw"], 1)) for a, r in top])
    print("low K:", [(a, round(r["kurtosis_raw"], 2)) for a, r in sorted(L.items(), key=lambda t: t[1]["kurtosis_raw"])[:3]])
    print("non-monotone D(b):", [a for a, r in L.items() if any(r["D"][x] <= r["D"][y] for x, y in zip((2, 3, 4, 5, 6), (3, 4, 5, 6, 8)))])
    print("direct check max |err|:", max(abs(v) for v in M["direct_check"].values()), len(M["direct_check"]))
    print("D(2) share top3:", [(a, round(r["D"][2] / sum(x["D"][2] for x in L.values()), 3)) for a, r in sorted(L.items(), key=lambda t: -t[1]["D"][2])[:3]])
json.dump(out, open("/workspace/ee127_rd_quant/results/gate2.json", "w"), indent=1)
