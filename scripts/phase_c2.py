"""C2: lm-eval for Hadamard, and entropy-rate allocation solved at Plain Fisher's exact size."""
from phasec_lib import *


def main():
    for m in ("qwen3", "lfm3"):
        F = fisher_runs(m); L = fisher_stats(m); had = json.load(open(f"{ROOT}/artifacts/results_{m}_hadamard.json"))["runs"]; B_ = Bench(m)
        for R in ("3.0", "4.0"): B_.run(f"hadamard_rd_{R}", "had", had[f"empirical_rd_{R}"]["bits"], lm=True, target=float(R))
        for R in ("3.0", "3.5", "4.0"):
            tgt = F[f"empirical_rd_{R}"]["rans_eff_bpp"]; b = solve(L, tgt, eff=True); r = B_.run(f"entropy_matched_{R}", "rtn", b, lm=R != "4.0", target_rans_eff_bpp=tgt)
            print("MATCH", m, R, "target", round(tgt, 4), "got", round(r["rans_eff_bpp"], 4), flush=True); assert SMOKE or abs(r["rans_eff_bpp"] - tgt) <= 0.01
            if SMOKE: break
        B_.close()
        if SMOKE: break
    print("C2_DONE", flush=True)


if __name__ == "__main__": main()
