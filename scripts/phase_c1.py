"""C1: why does Fisher allocation hurt Qwen3 on ARC-Easy?"""
from collections import Counter
from phasec_lib import *


def main():
    h = {}
    for m in ("qwen3", "lfm3"):
        R = fisher_runs(m)
        for k in ("empirical_rd_3.0", "empirical_rd_4.0"):
            b = R[k]["bits"]; c = Counter(b.values()); h[f"{m}/{k}"] = dict(layers_per_bit={x: c.get(x, 0) for x in BITS}, two_bit_layers=[n for n in b if b[n] == 2]); print("HIST", m, k, h[f"{m}/{k}"]["layers_per_bit"], h[f"{m}/{k}"]["two_bit_layers"], flush=True)
    write_json(h, f"{OUT}/c1_bit_histograms.json")
    L0 = fisher_stats("qwen3"); nH, nF = (8, 2) if SMOKE else (128, 64); alt = {}
    files = {k: f"{OUT}/rd_stats_qwen3_{k}.pt" for k in ("c4fisher", "truefisher")}
    if all(os.path.exists(f) for f in files.values()): alt = {k: torch.load(f, weights_only=False) for k, f in files.items()}
    else:
        model, tok = load("qwen3"); lin = backbone_linears(model); wt = wt2_ids(tok, "train")[: 128 * T].view(128, T); c4 = c4_train_ids(tok, 64); ch = {}; w4 = {}
        for src, ids in (("wt2", wt[:nH]), ("c4", c4[:min(nH, 64)])):
            H, own = grams(model, lin, ids); worst = 0
            for n, x, _ in lin:
                Hg = H[own[n]].cuda()
                for b in BITS: ch[(src, n, b)] = chan_err(quantize(x.weight, b)[2] - x.weight.float(), Hg).cpu()
                if src == "wt2": worst = max(worst, max(abs(ch[(src, n, b)].sum().item() / L0[n]["D_local"][b] - 1) for b in BITS))
                else: w4[n] = Hg.diagonal().double().mean().item()
            if src == "wt2": print("H check vs saved D_l", worst, flush=True); assert SMOKE or worst < 1e-3
            del H
        del model, lin, x; gc.collect(); torch.cuda.empty_cache()
        for k, src, ids, tf in (("c4fisher", "c4", c4[:nF], False), ("truefisher", "wt2", wt[:nF], True)):
            F = output_fisher("qwen3", ids, true_fisher=tf)
            alt[k] = {n: dict(n_params=r["n_params"], sub_tag=r["sub_tag"], sigma2=r["sigma2"], entropies=r["entropies"], fisher=F[n].float(), w_sens=0.5 * F[n].mean().item() * (w4[n] if src == "c4" else r["w_local"]), D={b: 0.5 * (F[n] * ch[(src, n, b)]).sum().item() for b in BITS}) for n, r in L0.items()}
            torch.save(alt[k], files[k])
    rank = lambda v: np.argsort(np.argsort(v)); cmp = {}
    for k, L in alt.items():
        for b in (3, 4):
            x, y = np.array([L0[n]["D"][b] / L0[n]["n_params"] for n in L0]), np.array([L[n]["D"][b] / L[n]["n_params"] for n in L0]); cmp[f"{k}/{b}"] = dict(spearman=float(np.corrcoef(rank(x), rank(y))[0, 1]), total=float(sum(L[n]["D"][b] for n in L)), total_wt2_empirical=float(sum(L0[n]["D"][b] for n in L0)))
    print("CMP", cmp, flush=True); write_json(cmp, f"{OUT}/c1_fisher_comparison.json")
    B_ = Bench("qwen3"); base = fisher_runs("qwen3")
    same = solve(L0, 4.0, {n: tuple(b for b in BITS if b >= 3) for n in L0}) == base["empirical_rd_4.0"]["bits"]; print("FLOOR3_AT_R4_IDENTICAL", same, flush=True); write_json(dict(floor3_at_R4_identical_to_unclamped=same), f"{OUT}/c1a_floor3.json")
    for R in (3.0, 4.0):
        A = {n: tuple(b for b in BITS if b >= (R if r["sub_tag"] == "mlp" else 2)) for n, r in L0.items()}
        for rid, L, al in ((f"c1a_mlp_floor_{R}", L0, A), (f"c1b_c4_fisher_{R}", alt["c4fisher"], None), (f"c1c_true_fisher_{R}", alt["truefisher"], None)):
            bits = solve(L, R, al); d = sum(bits[n] != base[f"empirical_rd_{R}"]["bits"][n] for n in bits); B_.run(rid, "rtn", bits, lm=True, target=R, layers_changed_vs_wt2_fisher=d)
            if SMOKE: break
    B_.close(); print("C1_DONE", flush=True)


if __name__ == "__main__": main()
