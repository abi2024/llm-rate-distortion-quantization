"""C4: hidden-state drift by depth, per-chunk NLL for the plain runs, paired bootstrap CIs."""
from phasec_lib import *


def main():
    drift = {}
    for m in (["qwen3"] if SMOKE else ["qwen3", "lfm3"]):
        F = fisher_runs(m); B_ = Bench(m); L = list(B_.model.model.layers)
        for c in ("fp16", "uniform_3", "uniform_4", "empirical_rd_3.0", "empirical_rd_4.0"):
            r = B_.run(f"plain_{c}", "rtn", F[c].get("bits"), code=False)
            if not SMOKE: assert abs(r["wt2_ppl"] / F[c]["wt2_ppl"] - 1) < 2e-3, (c, r["wt2_ppl"], F[c]["wt2_ppl"])
            if SMOKE and c == "uniform_3": break
        nc = 1 if SMOKE else 8; ids = B_.data["wt2"][: nc * T].view(nc, T); cap = {}
        hs = [l.register_forward_hook(lambda mod, a, o, i=i: cap.__setitem__(i, (o[0] if isinstance(o, tuple) else o).detach()[0].float())) for i, l in enumerate(L)]
        def hidden(bits):
            for n, x, _ in B_.lin: x.weight.data.copy_(B_.orig[n] if bits is None else B_.symbols("rtn", n, bits[n])[1])
            for j in range(nc): cap.clear(); B_.model.model(input_ids=ids[j:j + 1].cuda(), use_cache=False); yield j, {i: v.clone() for i, v in cap.items()}
        ref = {j: {i: v.cpu() for i, v in h.items()} for j, h in hidden(None)}
        for c in ("uniform_3", "empirical_rd_2.5", "empirical_rd_3.0", "empirical_rd_4.0"):
            num, den, tr = np.zeros(len(L)), np.zeros(len(L)), [[] for _ in L]
            for j, h in hidden(F[c]["bits"]):
                for i, v in h.items():
                    assert v.shape == ref[j][i].shape == (T, v.shape[-1]); x = ref[j][i].cuda(); d = v - x; num[i] += (d.double() ** 2).sum().item(); den[i] += (x.double() ** 2).sum().item(); tr[i].append((d.norm(dim=-1) / x.norm(dim=-1)).cpu())
            drift[f"{m}/{c}"] = dict(frobenius=np.sqrt(num / den).tolist(), median_token=[float(torch.cat(t).median()) for t in tr]); print("DRIFT", m, c, "frob", [round(x, 3) for x in drift[f"{m}/{c}"]["frobenius"]], "median token", [round(x, 3) for x in drift[f"{m}/{c}"]["median_token"]], flush=True)
        drift[f"{m}/layer_types"] = list(getattr(B_.model.config, "layer_types", None) or [])
        for h in hs: h.remove()
        B_.close()
    write_json(drift, f"{OUT}/activation_drift.json")
    s = read_store(); rng = np.random.default_rng(0); out = {}; pairs = []
    for m in ("qwen3", "lfm3"):
        for R in ("3", "4"):
            pairs += [(m, f"plain_empirical_rd_{R}.0", f"plain_uniform_{R}"), (m, f"gptq_rd_{R}.0", f"gptq_uniform_{R}"), (m, f"gptq_uniform_{R}", f"plain_uniform_{R}"), (m, f"hadamard_rd_{R}.0", f"plain_empirical_rd_{R}.0"), (m, f"entropy_matched_{R}.0", f"plain_empirical_rd_{R}.0")]
            if m == "qwen3": pairs += [(m, f"{k}_{R}.0", f"plain_{b}") for k in ("c1a_mlp_floor", "c1b_c4_fisher", "c1c_true_fisher") for b in (f"uniform_{R}", f"empirical_rd_{R}.0")]
    for m, a, b in pairs:
        x, y = s.get(f"{m}/{a}"), s.get(f"{m}/{b}")
        if not x or not y: continue
        for d in ("wt2", "c4"):
            z = np.array(x[f"{d}_nll"]) - np.array(y[f"{d}_nll"]); bs = z[rng.integers(0, len(z), (10000, len(z)))].mean(1); lo, hi = np.percentile(bs, [2.5, 97.5])
            out[f"{m}|{a}|{b}|{d}"] = dict(diff_nats=float(z.mean()), lo=float(lo), hi=float(hi), ppl_change_pct=100 * (math.exp(z.mean()) - 1), pct_lo=100 * (math.exp(lo) - 1), pct_hi=100 * (math.exp(hi) - 1), excludes_zero=bool(lo > 0 or hi < 0), chunks_better=int((z < 0).sum()), n=len(z))
            print("BOOT", m, a, "-", b, d, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[f"{m}|{a}|{b}|{d}"].items()}, flush=True)
    write_json(out, f"{OUT}/bootstrap_ci.json"); print("C4_DONE", flush=True)


if __name__ == "__main__": main()
