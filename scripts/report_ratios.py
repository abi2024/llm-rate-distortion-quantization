"""Median measured/predicted distortion from the saved .pt files."""
import json, statistics as st, torch
out = {}
for m in ("qwen3", "lfm3"):
    d = torch.load(f"/workspace/ee127_rd_quant/artifacts/rd_stats_{m}.pt", weights_only=False); L = list(d["layers"].values())
    assert "0.5" in d["meta"]["quantizer"] and not d["meta"]["nonfinite_layers"]
    print(m, "|", d["meta"]["quantizer"], "| direct check max", max(abs(v) for v in d["meta"]["direct_check"].values()))
    for b in (2, 3, 4, 5, 6, 8):
        P = sum(r["n_params"] for r in L)
        row = dict(rate_b=st.median(r["D"][b] / r["predicted_bennett_mse"][b] for r in L),
                   rate_H=st.median(r["D"][b] / (r["predicted_bennett_mse"][b] * 4 ** (b - r["entropies"][b])) for r in L),
                   H=sum(r["entropies"][b] * r["n_params"] for r in L) / P)
        out[f"{m}/{b}"] = row
        print("RATIO", m, b, {k: round(v, 3) for k, v in row.items()})
json.dump(out, open("/workspace/ee127_rd_quant/results/bennett_ratios.json", "w"), indent=1)
