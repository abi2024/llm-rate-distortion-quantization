"""Diagnostic only: does the F-times-H independence assumption matter? Allocations from per-token joint estimates, WT2 PPL."""
import json, torch
from collections import Counter
from rdq_common import load, backbone_linears, wt2_ids, ppl
from rdq_quant import quantize
from run_rd_sweep import lagr, rate
torch.set_grad_enabled(False); out = {}
for m in ("qwen3", "lfm3"):
    model, tok = load(m); ids = wt2_ids(tok); lin = backbone_linears(model); o = {n: x.weight.data.clone() for n, x, _ in lin}
    L = torch.load(f"../artifacts/rd_stats_{m}_fisher.pt", weights_only=False)["layers"]
    for key in ("D_joint_diag", "D_joint_full"):
        N = {n: dict(r, D=r[key]) for n, r in L.items()}
        for R in (2.5, 3.0, 3.5, 4.0):
            b, _ = lagr(N, R)
            for n, x, _ in lin: x.weight.data.copy_(quantize(o[n], b[n])[2])
            v = ppl(model, ids, 64)[0]; out[f"{m}/{key}/{R}"] = dict(wt2_ppl=v, rate=rate(b, L), bits=b)
            print("VAR", m, key, R, round(v, 3), round(rate(b, L), 3), dict(sorted(Counter(b.values()).items())), flush=True)
    del model; torch.cuda.empty_cache()
json.dump(out, open("../results/diag_fisher_variants.json", "w"), indent=1); print("VAR_DONE")
