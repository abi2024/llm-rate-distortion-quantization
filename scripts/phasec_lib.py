"""Phase C shared code: calibration statistics, allocation, GPTQ, and one evaluation path that records per-chunk NLL and per-question correctness."""
import gc, json, math, multiprocessing as mp, os, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np, torch, torch.nn.functional as Fn
from rdq_common import backbone_linears, load, wt2_ids
from rdq_quant import BITS, GROUP, quantize
from run_rd_sweep import huffman_lengths, rans_job
SMOKE = os.environ.get("SMOKE") == "1"; ROOT = "/workspace/ee127_rd_quant"; OUT = f"{ROOT}/artifacts/phase_c" + ("_smoke" if SMOKE else ""); os.makedirs(OUT, exist_ok=True)
STORE = f"{OUT}/results_phase_c.json"; T = 2048; CH = 2 if SMOKE else 64
TASKS = ["piqa", "arc_easy", "hellaswag", "winogrande"]
torch.set_grad_enabled(False)


def fisher_runs(m): return json.load(open(f"{ROOT}/results/results_{m}_fisher.json"))["runs"]
def fisher_stats(m): return torch.load(f"{ROOT}/artifacts/rd_stats_{m}_fisher.pt", weights_only=False)["layers"]
def read_store(): return json.load(open(STORE)) if os.path.exists(STORE) else {}
def write_json(o, p): json.dump(o, open(p + ".tmp", "w"), indent=1); os.replace(p + ".tmp", p)


def c4_train_ids(tok, n):
    """First C4 *train* documents, disjoint from the C4 validation text used for evaluation."""
    p = f"{ROOT}/artifacts/phase_c_c4_train_text.json"
    if not os.path.exists(p):
        from datasets import load_dataset
        docs, k = [], 0
        for d in load_dataset("allenai/c4", "en", split="train", streaming=True):
            docs.append(d["text"]); k += len(d["text"])
            if k > 1_500_000: break
        write_json(docs, p)
    ids = tok("\n\n".join(json.load(open(p))), return_tensors="pt").input_ids[0]; assert ids.numel() >= n * T
    return ids[: n * T].view(n, T)


def grams(model, lin, ids, bs=8):
    H, owner, held = {}, {}, {}
    def pre(name):
        def f(m, args):
            x = args[0]
            if held.get("o") and held["x"].data_ptr() == x.data_ptr() and held["x"].shape == x.shape: owner[name] = held["o"]; return
            held["x"], held["o"] = x, name; owner[name] = name
            X = x.reshape(-1, x.shape[-1]).float(); g = (X.T @ X).cpu(); H[name] = H[name].add_(g) if name in H else g
        return f
    hs = [m.register_forward_pre_hook(pre(n)) for n, m, _ in lin]
    for i in range(0, len(ids), bs): held.clear(); model.model(input_ids=ids[i:i + bs].cuda(), use_cache=False)
    for h in hs: h.remove()
    held.clear()
    for n in H: H[n] /= ids.numel()
    return H, owner


def chan_err(E, Hg): return ((E @ Hg) * E).double().sum(1)


def output_fisher(key, ids, true_fisher=False, seed=0):
    """Diagonal output Fisher in float32, sum-loss units. true_fisher: labels sampled from the model's own softmax."""
    model, _ = load(key, dtype=torch.float32); model.requires_grad_(False)
    if key == "qwen3": model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False)); model.train()
    lin = backbone_linears(model); model.get_input_embeddings().register_forward_hook(lambda m, i, o: o.requires_grad_(True))
    F = {n: torch.zeros(m.out_features, dtype=torch.float64, device="cuda") for n, m, _ in lin}; fired = [0]
    def bwd(n):
        def f(mod, gi, go): F[n].add_(((go[0][0].float() * (T - 1)).double() ** 2).sum(0)); fired[0] += 1
        return f
    for n, m, _ in lin: m.register_full_backward_hook(bwd(n))
    gen = torch.Generator("cuda").manual_seed(seed)
    with torch.enable_grad():
        for x in ids:
            x = x[None].cuda(); lg = model(input_ids=x, use_cache=False).logits[0, :-1].float()
            if true_fisher:
                with torch.no_grad(): y = torch.multinomial(lg.softmax(-1), 1, generator=gen)[:, 0]
            else: y = x[0, 1:]
            Fn.cross_entropy(lg, y).backward(); del lg
    assert fired[0] == len(ids) * len(lin)
    F = {n: (v / ids.numel()).cpu() for n, v in F.items()}; assert all(torch.isfinite(v).all() and v.max() > 0 for v in F.values())
    del model; gc.collect(); torch.cuda.empty_cache(); return F


def solve(L, R, allowed=None, eff=False):
    """min sum D + lambda * rate. Rate is fixed bits, or (eff=True) entropy + 16-bit probability tables + 0.125. Returns the largest rate <= R."""
    P = sum(r["n_params"] for r in L.values())
    def cost(r, b): return r["n_params"] * r["entropies"][b] + 16 * 2 ** b if eff else r["n_params"] * b
    def rt(bits): return sum(cost(L[n], b) for n, b in bits.items()) / P + (0.125 if eff else 0)
    def f(t):
        lam = math.exp(t); return {n: min(allowed[n] if allowed else BITS, key=lambda b: (r["D"][b] + lam * cost(r, b), b)) for n, r in L.items()}
    lo, hi = -80.0, 40.0; assert rt(f(hi)) <= R + 1e-9, f"infeasible: floor rate {rt(f(hi))}"
    for _ in range(200):
        mid = (lo + hi) / 2
        if rt(f(mid)) <= R + 1e-9: hi = mid
        else: lo = mid
    return f(hi)


def had_rot(W, _c={}):
    if "Q" not in _c:
        h = torch.ones(1, 1, device="cuda")
        while h.shape[0] < GROUP: h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
        _c["Q"] = h / math.sqrt(GROUP)
    return (W.float().view(W.shape[0], -1, GROUP) @ _c["Q"]).view_as(W)


def gptq(W, H, damp=0.01):
    """GPTQ for all bit-widths at once; rows may come from several layers that share H. Natural column order, block = group = 128,
    scale per group from the error-compensated weights at group start. Returns int8 symbols [bits, rows, cols] and FP16 scales."""
    H = H.double().cuda(); d = H.diagonal(); dead = d == 0; H[dead, dead] = 1; W = W.float().clone(); W[:, dead] = 0
    H.diagonal().add_(damp * d.mean()); U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True).float(); del H
    nb, (r, c) = len(BITS), W.shape; X = W.expand(nb, r, c).clone(); Q = torch.empty(nb, r, c, dtype=torch.int8, device="cuda"); S = torch.empty(nb, r, c // GROUP, dtype=torch.float16, device="cuda")
    hi = torch.tensor([2 ** (b - 1) - 1 for b in BITS], device="cuda").float()[:, None]
    for g in range(c // GROUP):
        i1, i2 = g * GROUP, (g + 1) * GROUP; w = X[:, :, i1:i2].clone(); s = (w.abs().amax(-1) / (hi + 0.5)).half(); S[:, :, g] = s; s = s.float(); inv = torch.where(s > 0, 1 / s.clamp_min(1e-12), 0.0)
        U1 = U[i1:i2, i1:i2]; Er = torch.empty_like(w)
        for i in range(GROUP):
            q = torch.minimum(torch.maximum((w[:, :, i] * inv).round(), -hi - 1), hi); e = (w[:, :, i] - q * s) / U1[i, i]
            if i + 1 < GROUP: w[:, :, i + 1:].sub_(e[:, :, None] * U1[i, i + 1:])
            Er[:, :, i] = e; Q[:, :, i1 + i] = q.to(torch.int8)
        if i2 < c: X[:, :, i2:].sub_(Er @ U[i1:i2, i2:])
    return Q, S


def dequant(q, s): r, c = q.shape; return (q.float().view(r, c // GROUP, GROUP) * s.float()[:, :, None]).view(r, c)


class Bench:
    def __init__(self, key):
        self.key = key; self.model, self.tok = load(key); self.lin = backbone_linears(self.model); self.orig = {n: m.weight.data.clone() for n, m, _ in self.lin}
        self.tag = {n: r["sub_tag"] for n, r in fisher_stats(key).items()}; self.P = sum(w.numel() for w in self.orig.values())
        c4 = self.tok("\n\n".join(json.load(open(f"{ROOT}/artifacts/c4_val_text.json"))), return_tensors="pt").input_ids[0]
        self.data = {"wt2": wt2_ids(self.tok), "c4": c4}; self.cache = {}; self.pool = ProcessPoolExecutor(8, mp_context=mp.get_context("spawn")); self.gq = None

    def symbols(self, kind, n, b):
        """(integer symbols, effective weight in the original basis)"""
        if kind == "rtn": q, _, w = quantize(self.orig[n], b); return q, w
        if kind == "had": q, _, w = quantize(had_rot(self.orig[n]), b); return q, had_rot(w)
        q, s = self.gq[n]; i = BITS.index(b); q, s = q[i].cuda(), s[i].cuda(); return q, dequant(q, s)

    def nll(self, ids):
        out = []
        for c in range(CH):
            x = ids[c * T:(c + 1) * T][None].cuda(); lg = self.model(input_ids=x, use_cache=False).logits[0, :-1].float(); assert torch.isfinite(lg).all()
            out.append(Fn.cross_entropy(lg, x[0, 1:]).double().item())
        return out

    def code(self, kind, bits):
        names = list(bits)[:3] if SMOKE else list(bits); futs = []; os.makedirs("/tmp/rdqc", exist_ok=True)
        for n in names:
            b = bits[n]; k = (kind, n, b)
            if k in self.cache: continue
            q, _ = self.symbols(kind, n, b); cnt = torch.bincount((q.flatten().int() + 2 ** (b - 1)).long(), minlength=2 ** b).cpu().numpy(); p = f"/tmp/rdqc/{self.key}_{kind}_{n}_{b}.npy"
            np.save(p, q.flatten().to(torch.int8).cpu().numpy()); futs.append((k, cnt, self.pool.submit(rans_job, p, cnt, b)))
            if len(futs) % 32 == 0: futs[-24][2].result()
        for k, cnt, f in futs:
            z, m = f.result(); assert m == cnt.sum(); tb = 2 ** k[2]; pr = cnt[cnt > 0] / m
            self.cache[k] = dict(rans=z + 16 * tb, huffman=sum(int(c) * l for c, l in zip(cnt, huffman_lengths(cnt))) + 8 * tb, shannon=float(-(pr * np.log2(pr)).sum() * m) + 16 * tb)
        p = sum(self.orig[n].numel() for n in names)
        return {f"{x}_eff_bpp": sum(self.cache[(kind, n, bits[n])][x] for n in names) / p + 0.125 for x in ("huffman", "rans", "shannon")}

    def lm_eval(self):
        import lm_eval
        from lm_eval.models.huggingface import HFLM
        for bs in (32, 16, 8, 4):
            try:
                r = lm_eval.simple_evaluate(model=HFLM(pretrained=self.model, tokenizer=self.tok, batch_size=bs, softmax_dtype=torch.float32, max_length=4096), tasks=TASKS, num_fewshot=0, limit=8 if SMOKE else None, log_samples=True, bootstrap_iters=0); break
            except torch.OutOfMemoryError: gc.collect(); torch.cuda.empty_cache()
        out = {}
        for k in TASKS:
            s = sorted(r["samples"][k], key=lambda z: z["doc_id"]); d = dict(n=len(s))
            for q in ("acc", "acc_norm"):
                if q in s[0]: v = [int(z[q]) for z in s]; d[q] = sum(v) / len(v); d[q + "_per_doc"] = "".join(map(str, v)); assert abs(d[q] - r["results"][k][f"{q},none"]) < 1e-6
            out[k] = d
        return out

    def run(self, run_id, kind, bits, lm=False, code=True, **extra):
        """bits None = FP16. Skips work already stored, so a restarted task resumes."""
        rid = f"{self.key}/{run_id}"; r = read_store().get(rid, {})
        if r.get("wt2_nll") and (not lm or "lm" in r): print("SKIP", rid, flush=True); return r
        t = time.time(); r.update(extra)
        for n, m, _ in self.lin: m.weight.data.copy_(self.orig[n] if bits is None else self.symbols(kind, n, bits[n])[1])
        if not r.get("wt2_nll"):
            for k, ids in self.data.items(): r[f"{k}_nll"] = self.nll(ids); r[f"{k}_ppl"] = math.exp(sum(r[f"{k}_nll"]) / CH)
            if bits is not None:
                g = {}
                for n, b in bits.items(): e = g.setdefault(self.tag[n], [0, 0]); e[0] += b * self.orig[n].numel(); e[1] += self.orig[n].numel()
                r.update(kind=kind, bits=bits, fixed_eff_bpp=sum(b * self.orig[n].numel() for n, b in bits.items()) / self.P + 0.125, avg_bits_by_op={k: v[0] / v[1] for k, v in g.items()})
                if code: r.update(self.code(kind, bits))
        if lm: r["lm"] = self.lm_eval()
        s = read_store(); s[rid] = r; write_json(s, STORE)
        print("RUNC", rid, {k: round(v, 4) for k, v in r.items() if isinstance(v, float)}, {k: round(v.get("acc_norm", v["acc"]), 4) for k, v in r.get("lm", {}).items()}, f"{time.time()-t:.0f}s", flush=True)
        return r

    def close(self): self.pool.shutdown(); del self.model, self.orig; self.gq = None; gc.collect(); torch.cuda.empty_cache()
