"""Control added by request after C2: Hadamard rotation with uniform 3 and 4 bits, both models. Separates rotation from Fisher allocation."""
from phasec_lib import *
KEYT = dict(piqa="acc_norm", arc_easy="acc_norm", hellaswag="acc_norm", winogrande="acc")


def main():
    for m in (["qwen3"] if SMOKE else ["qwen3", "lfm3"]):
        B_ = Bench(m)
        for b in ((3,) if SMOKE else (3, 4)): B_.run(f"hadamard_uniform_{b}", "had", {n: b for n, _, _ in B_.lin}, lm=True)
        B_.close()
    if not SMOKE:
        S = read_store(); rng = np.random.default_rng(0); out = {}
        for m in ("qwen3", "lfm3"):
            old = json.load(open(f"{ROOT}/artifacts/results_{m}_hadamard.json"))["runs"]
            for b in (3, 4):
                x = S[f"{m}/hadamard_uniform_{b}"]; print("CHECK_PHASE_B", m, b, round(x["wt2_ppl"], 4), {k: v for k, v in old.get(f"uniform_{b}", {}).items() if k in ("wt2_ppl", "rans_eff_bpp")}, flush=True)
                for a, c in ((f"hadamard_rd_{b}.0", f"hadamard_uniform_{b}"), (f"hadamard_uniform_{b}", f"plain_uniform_{b}")):
                    for d in ("wt2", "c4"):
                        z = np.array(S[f"{m}/{a}"][f"{d}_nll"]) - np.array(S[f"{m}/{c}"][f"{d}_nll"]); n = len(z); bs = z[rng.integers(0, n, (10000, n))].mean(1); lo, hi = np.percentile(bs, [2.5, 97.5]); pc = lambda v: float(100 * (math.exp(v) - 1))
                        out[f"{m}|{a}|{c}|{d}"] = dict(diff_nats=float(z.mean()), lo=float(lo), hi=float(hi), ppl_change_pct=pc(z.mean()), pct_lo=pc(lo), pct_hi=pc(hi), excludes_zero=bool(lo > 0 or hi < 0), chunks_better=int((z < 0).sum()), n=n)
        write_json(out, f"{OUT}/bootstrap_ci_hadamard.json")
    print("C5_DONE", flush=True)


if __name__ == "__main__": main()
