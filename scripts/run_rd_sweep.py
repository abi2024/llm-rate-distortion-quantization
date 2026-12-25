"""Gate 3: rate allocation sweep, entropy coding with full lossless verification, WT2 and C4 PPL."""
import argparse, heapq, json, math, os, time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np

BITS = (2, 3, 4, 5, 6, 8)
TARGETS = (2.25, 2.5, 3.0, 3.5, 4.0)
ROOT = "/workspace/ee127_rd_quant"
TMP = "/tmp/rdq"


def huffman_lengths(cnt):
    """Exact Huffman code lengths from a min-heap prefix tree."""
    h = [(int(c), i, (i,)) for i, c in enumerate(cnt) if c > 0]
    L = [0] * len(cnt)
    if len(h) == 1: L[h[0][1]] = 1; return L
    heapq.heapify(h); k = len(cnt)
    while len(h) > 1:
        a = heapq.heappop(h); b = heapq.heappop(h)
        for s in a[2] + b[2]: L[s] += 1
        heapq.heappush(h, (a[0] + b[0], k, a[2] + b[2])); k += 1
    return L


def rans_job(path, cnt, b):
    """Encode the whole layer with constriction rANS, decode the whole layer, require exact equality.
    The model is built from the 16-bit table that is charged as overhead."""
    import constriction
    Ans, Cat = constriction.stream.stack.AnsCoder, constriction.stream.model.Categorical
    sym = np.load(path).astype(np.int32) + 2 ** (b - 1); os.remove(path)
    n = sym.size; cnt = np.asarray(cnt)
    assert (np.bincount(sym, minlength=2 ** b) == cnt).all()
    tab = np.where(cnt > 0, np.maximum(1, np.round(cnt / n * 65535)), 0).astype(np.uint16)
    model = Cat(tab.astype(np.float64) / tab.sum(dtype=np.int64), perfect=False)
    c = Ans(); c.encode_reverse(sym, model); comp = c.get_compressed()
    dec = Ans(comp).decode(model, n)
    assert dec.size == n and np.array_equal(dec, sym), "rANS round trip failed"
    return int(comp.size) * 32, n


def rate(bits, L): return sum(bits[n] * r["n_params"] for n, r in L.items()) / sum(r["n_params"] for r in L.values())


def bisect(f, lo, hi, L, R):
    """f(log x) gives an allocation whose rate falls as x rises; returns the largest rate <= R."""
    assert rate(f(hi), L) <= R <= rate(f(lo), L)
    for _ in range(200):
        mid = (lo + hi) / 2
        if rate(f(mid), L) <= R: hi = mid
        else: lo = mid
    return f(hi), hi


def rwf(L, R):
    """Gaussian reverse water-filling: r = max(0, 0.5 log2(c w sigma2 / theta)), rounded to the grid; theta bisected on the rounded rate."""
    C = math.pi * math.e / 6
    v = {n: math.log(C * r["w_sens"] * r["sigma2"]) for n, r in L.items()}
    def f(t): return {n: min(BITS, key=lambda b: (abs(b - max(0.0, 0.5 * (x - t) / math.log(2))), b)) for n, x in v.items()}
    return bisect(f, min(v.values()) - 30, max(v.values()) + 5, L, R)


def lagr(L, R):
    """argmin_b D(b) + lambda n b over measured D(b); lambda bisected."""
    def f(t):
        lam = math.exp(t)
        return {n: min(BITS, key=lambda b: (r["D"][b] + lam * r["n_params"] * b, b)) for n, r in L.items()}
    return bisect(f, -80, 40, L, R)


def main():
    import torch
    from rdq_common import MODELS, load, backbone_linears, wt2_ids, ppl
    from rdq_quant import quantize
    ap = argparse.ArgumentParser(); ap.add_argument("model"); ap.add_argument("--chunks", type=int, default=64); ap.add_argument("--suffix", default=""); a = ap.parse_args()
    torch.set_grad_enabled(False); os.makedirs(TMP, exist_ok=True); T0 = time.time()
    pool = ProcessPoolExecutor(8, mp_context=mp.get_context("spawn"))
    S = torch.load(f"{ROOT}/artifacts/rd_stats_{a.model}{a.suffix}.pt", weights_only=False); L = S["layers"]
    assert "0.5" in S["meta"]["quantizer"]
    model, tok = load(a.model); lin = backbone_linears(model); assert [n for n, _, _ in lin] == list(L)
    orig = {n: m.weight.data.clone() for n, m, _ in lin}
    P = sum(r["n_params"] for r in L.values())
    # C4: the same documents for both models, joined like WT2, no BOS
    cf = f"{ROOT}/artifacts/c4_val_text.json"
    if not os.path.exists(cf):
        from datasets import load_dataset
        docs, k = [], 0
        for d in load_dataset("allenai/c4", "en", split="validation", streaming=True):
            docs.append(d["text"]); k += len(d["text"])
            if k > 1_500_000: break
        json.dump(docs, open(cf, "w"))
    c4 = tok("\n\n".join(json.load(open(cf))), return_tensors="pt").input_ids[0]
    data = {"wt2": wt2_ids(tok), "c4": c4}
    assert all(v.numel() >= a.chunks * 2048 for v in data.values())
    runs, meta = {}, dict(objective=S["meta"].get("objective", "raw local output error"), model=MODELS[a.model], backbone_params=P, chunks=a.chunks, seq_len=2048, quantizer=S["meta"]["quantizer"],
        overhead="16/128 bpp FP16 scales on every method; rANS/Shannon + 2^b x 16-bit table per layer; Huffman + 2^b x 8-bit code lengths per layer",
        rwf="theta bisected so the rounded param-weighted rate is the largest <= R")
    out = f"{ROOT}/results/results_{a.model}{a.suffix}.json"
    assert a.suffix, "the raw-D_l baseline files are frozen"
    cache, stat = {}, dict(layers=0, weights=0)

    def code(pairs):
        todo = [x for x in dict.fromkeys(pairs) if x not in cache]
        futs = []
        for n, b in todo:
            q, _, _ = quantize(orig[n], b); cnt = torch.bincount((q.flatten() + 2 ** (b - 1)).long(), minlength=2 ** b).cpu().numpy()
            assert (cnt == L[n]["hist"][b].numpy()).all()
            p = f"{TMP}/{a.model}_{n}_{b}.npy"; np.save(p, q.flatten().to(torch.int8).cpu().numpy())
            futs.append((n, b, cnt, pool.submit(rans_job, p, cnt, b)))
            if len(futs) % 32 == 0: futs[-24][3].result()
        for n, b, cnt, f in futs:
            bits, m = f.result(); npar = L[n]["n_params"]; assert m == npar
            stat["layers"] += 1; stat["weights"] += m
            tb = 2 ** b
            cache[(n, b)] = dict(rans=bits + 16 * tb, huff=sum(int(c) * l for c, l in zip(cnt, huffman_lengths(cnt))) + 8 * tb,
                                 shan=L[n]["entropies"][b] * npar + 16 * tb)
            assert cache[(n, b)]["shan"] <= cache[(n, b)]["rans"] and cache[(n, b)]["shan"] <= cache[(n, b)]["huff"] + 8 * tb + 1

    def evaluate(run_id, bits, extra=None):
        t = time.time(); r = dict(run_id=run_id, **(extra or {}))
        for n, m, _ in lin: m.weight.data.copy_(orig[n] if bits is None else quantize(orig[n], bits[n])[2])
        for k, ids in data.items():
            r[f"{k}_ppl"], bad = ppl(model, ids, a.chunks); assert bad == 0
        t_eval = time.time() - t
        if bits is not None:
            code([(n, bits[n]) for n in L])
            r["fixed_eff_bpp"] = rate(bits, L) + 0.125
            for k, c in (("huffman", "huff"), ("rans", "rans"), ("shannon", "shan")): r[f"{k}_eff_bpp"] = sum(cache[(n, bits[n])][c] for n in L) / P + 0.125
            r["total_D"] = sum(L[n]["D"][bits[n]] for n in L); g = {}
            for n, x in L.items(): e = g.setdefault(x["sub_tag"], [0, 0]); e[0] += bits[n] * x["n_params"]; e[1] += x["n_params"]
            r["avg_bits_by_op"] = {k: v[0] / v[1] for k, v in g.items()}; r["bits"] = bits
            r["wt2_ratio"] = r["wt2_ppl"] / runs["fp16"]["wt2_ppl"]; r["c4_ratio"] = r["c4_ppl"] / runs["fp16"]["c4_ppl"]
        runs[run_id] = r
        json.dump(dict(meta=meta, rans_verified=stat, runs=runs), open(out, "w"), indent=1)
        print("RUN", a.model, json.dumps({k: v for k, v in r.items() if k != "bits"}), f"eval {t_eval:.1f}s total {time.time()-t:.1f}s", flush=True)

    evaluate("fp16", None)
    for b in (2, 3, 4): evaluate(f"uniform_{b}", {n: b for n in L})
    for R in TARGETS:
        b, t = rwf(L, R); evaluate(f"gaussian_rwf_{R}", b, dict(target=R, log_theta=t))
        b, t = lagr(L, R); evaluate(f"empirical_rd_{R}", b, dict(target=R, log_lambda=t))
    pool.shutdown()
    print("SWEEP_DONE", a.model, "rANS full-layer round trips", stat, f"{time.time()-T0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
