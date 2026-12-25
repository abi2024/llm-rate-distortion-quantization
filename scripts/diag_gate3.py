"""Sanity check of the quantize-and-evaluate path (diagnostic only, not part of the results). 16 chunks of WT2."""
import torch
from rdq_common import load, backbone_linears, wt2_ids, ppl
from rdq_quant import quantize
torch.set_grad_enabled(False)
for m in ("qwen3", "lfm3"):
    model, tok = load(m); ids = wt2_ids(tok); lin = backbone_linears(model); o = {n: x.weight.data.clone() for n, x, _ in lin}
    def go(label, f):
        for n, x, t in lin: x.weight.data.copy_(f(n, t))
        print("DIAG", m, label, round(ppl(model, ids, 16)[0], 4), flush=True)
    go("fp16", lambda n, t: o[n])
    for b in (8, 6, 4): go(f"uniform{b}_gptq_grid", lambda n, t: quantize(o[n], b)[2])
    go("uniform4_awq_grid", lambda n, t: quantize(o[n], 4, conv="maxint")[2])
    for k in sorted({t for _, _, t in lin}): go(f"4bit_only_{k}", lambda n, t: quantize(o[n], 4)[2] if t == k else o[n])
    if m == "qwen3": go("4bit_except_L27_down", lambda n, t: o[n] if n.endswith("layers.27.mlp.down_proj") else quantize(o[n], 4)[2])
    # independent reimplementation of the 4-bit quantizer, one group at a time
    n = lin[5][0]; W = o[n].float(); q = quantize(o[n], 4)[2]; bad = 0
    for r in (0, 7, 1023):
        for g in (0, 3, 15):
            w = W[r, g * 128:g * 128 + 128].cpu().tolist(); s = torch.tensor(max(abs(v) for v in w) / 7.5).half().item()
            ref = [max(-8, min(7, round(v / s))) * s for v in w]
            bad += sum(abs(a - b) > 1e-6 for a, b in zip(ref, q[r, g * 128:g * 128 + 128].cpu().tolist()))
    print("DIAG", m, "reference quantizer mismatches", bad, flush=True)
    del model; torch.cuda.empty_cache()
print("DIAG_DONE")
