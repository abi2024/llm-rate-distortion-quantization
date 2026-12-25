"""Diagnostic only: why does minimising sum D_l(b) lose to uniform? Not part of the Gate 3 results."""
import json, torch
from collections import Counter
from rdq_common import load, backbone_linears, wt2_ids, ppl
from rdq_quant import quantize
from run_rd_sweep import lagr, rate
torch.set_grad_enabled(False); out = {}
for m in ("qwen3", "lfm3"):
    model, tok = load(m); ids = wt2_ids(tok); tr = wt2_ids(tok, "train"); lin = backbone_linears(model); o = {n: x.weight.data.clone() for n, x, _ in lin}
    L = torch.load(f"../artifacts/rd_stats_{m}.pt", weights_only=False)["layers"]; runs = json.load(open(f"../results/results_{m}.json"))["runs"]
    pw, cnt = {n: 0.0 for n in L}, 0
    hs = [x.register_forward_hook(lambda mod, a, y, n=n: pw.__setitem__(n, pw[n] + (y.float() ** 2).double().sum().item())) for n, x, _ in lin]
    for i in range(0, 32, 8): model.model(input_ids=tr[i * 2048:(i + 8) * 2048].view(8, 2048).cuda(), use_cache=False); cnt += 8 * 2048
    for h in hs: h.remove()
    pw = {n: v / cnt for n, v in pw.items()}                     # tr(W H W^T): the layer's own output power
    def go(label, bits):
        for n, x, _ in lin: x.weight.data.copy_(o[n] if bits[n] is None else quantize(o[n], bits[n])[2])
        v = ppl(model, ids, 64)[0]; out[f"{m}/{label}"] = v; print("DIAG2", m, label, round(v, 3), flush=True)
    b4, b3 = runs["empirical_rd_4.0"]["bits"], runs["empirical_rd_3.0"]["bits"]
    print("DIAG2", m, "rd_4.0 layers per bit", dict(sorted(Counter(b4.values()).items())), "params at 2 bits %.3f" % (sum(L[n]["n_params"] for n in L if b4[n] == 2) / sum(r["n_params"] for r in L.values())))
    print("DIAG2", m, "rel err D/power of rd_4.0's 2-bit layers: median %.3f" % torch.tensor([L[n]["D"][2] / pw[n] for n in L if b4[n] == 2]).median().item(), "| uniform_3 median %.3f" % torch.tensor([L[n]["D"][3] / pw[n] for n in L]).median().item(), "| power max/min %.3g" % (max(pw.values()) / min(pw.values())))
    go("rd_4.0 only its 2-bit layers quantized", {n: 2 if b4[n] == 2 else None for n in L})
    go("rd_4.0 everything except its 2-bit layers", {n: None if b4[n] == 2 else b4[n] for n in L})
    N = {n: dict(r, D={b: d / pw[n] * r["n_params"] ** 0 for b, d in r["D"].items()}) for n, r in L.items()}
    for R in (2.5, 3.0, 3.5, 4.0):
        b, _ = lagr(N, R); go(f"output-normalised objective R={R} rate {rate(b, L):.3f} {dict(sorted(Counter(b.values()).items()))}", b)
    del model; torch.cuda.empty_cache()
json.dump(out, open("../results/diag_objective.json", "w"), indent=1); print("DIAG2_DONE")
