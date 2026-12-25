"""Phase C tables. Every number is read from saved JSON; the verdict section is written after review."""
import json, math, os
R = "/workspace/ee127_rd_quant"; O = f"{R}/artifacts/phase_c"; j = lambda p: json.load(open(p))
S = j(f"{O}/results_phase_c.json"); LB = j(f"{R}/artifacts/results_lm_eval.json")["results"]; FI = {m: j(f"{R}/results/results_{m}_fisher.json")["runs"] for m in ("qwen3", "lfm3")}
HD = {m: j(f"{R}/artifacts/results_{m}_hadamard.json")["runs"] for m in ("qwen3", "lfm3")}
KEY = dict(piqa="acc_norm", arc_easy="acc_norm", hellaswag="acc_norm", winogrande="acc"); out = []; P = out.append
def lm(m, k):
    if f"{m}/{k}" in S and "lm" in S[f"{m}/{k}"]: return S[f"{m}/{k}"]["lm"]
    return LB.get(f"{m}/{k.replace('plain_', '')}", {}).get("tasks")
def get(m, k):
    r = dict(S.get(f"{m}/{k}", {})); 
    if k.startswith("plain_"): r = {**FI[m][k.replace("plain_", "")], **{x: y for x, y in r.items() if x in ("wt2_ppl", "c4_ppl")}}
    return r
def pair(m, a, b, t):
    x, y = lm(m, a), lm(m, b)
    if not x or not y: return "–"
    p, q = x[t][KEY[t] + "_per_doc"], y[t][KEY[t] + "_per_doc"]; assert len(p) == len(q); n = len(p); w = sum(i > k for i, k in zip(p, q)); l = sum(i < k for i, k in zip(p, q)); d = (w - l) / n; s = math.sqrt(w + l - (w - l) ** 2 / n) / n
    lo, hi = 100 * (d - 1.96 * s), 100 * (d + 1.96 * s); v = f"{100*d:+.1f} [{lo:+.1f}, {hi:+.1f}]"; return f"**{v}**" if lo > 0 or hi < 0 else v
f = lambda r, k, p=3: f"{r[k]:.{p}f}" if k in r and r[k] is not None else "–"
def acc(m, k):
    x = lm(m, k); return " | ".join(f"{100*x[t][KEY[t]]:.2f}" for t in KEY) + f" | {25*sum(x[t][KEY[t]] for t in KEY):.2f}" if x else "– | – | – | – | –"
def table(m, ks):
    P("| Run | WT2 PPL | C4 PPL | Fixed bpp | Huffman | rANS | PIQA | ARC-Easy | HellaSwag | WinoGrande | Mean |"); P("|" + "---|" * 11)
    for k in ks: r = get(m, k); P(f"| {k} | {f(r,'wt2_ppl')} | {f(r,'c4_ppl')} | {f(r,'fixed_eff_bpp')} | {f(r,'huffman_eff_bpp')} | {f(r,'rans_eff_bpp')} | {acc(m,k)} |")
    P("")
def pairs(m, L):
    P("| Comparison | " + " | ".join(KEY) + " |"); P("|" + "---|" * 5)
    for a, b in L: P(f"| {a} − {b} | " + " | ".join(pair(m, a, b, t) for t in KEY) + " |")
    P("")
N = {"qwen3": "Qwen3", "lfm3": "LFM3"}
P("# EE 127 Phase C results\n"); P(open(f"{O}/verdict.md").read() if os.path.exists(f"{O}/verdict.md") else "<!--VERDICT-->\n")
P("Accuracy is in %, zero-shot (acc_norm; WinoGrande acc). Differences are accuracy points, paired by question, with 95% intervals; bold excludes zero. No correction for multiple comparisons. All sizes include 0.125 bpp for scales.\n")
P("## C1. Qwen3 ARC-Easy diagnosis\n"); H = j(f"{O}/c1_bit_histograms.json"); P("| Model, run | 2 | 3 | 4 | 5 | 6 | 8 |"); P("|" + "---|" * 7)
for k, v in H.items(): P(f"| {k} | " + " | ".join(str(v["layers_per_bit"][b]) for b in ("2", "3", "4", "5", "6", "8")) + " |")
P("")
for k, v in H.items(): P(f"- **{k}, 2-bit layers ({len(v['two_bit_layers'])}):** " + (", ".join(x.replace("model.layers.", "") for x in v["two_bit_layers"]) or "none"))
P(f"\nFloor b ≥ 3 at R = 4 gives the same allocation as no floor: **{j(f'{O}/c1a_floor3.json')['floor3_at_R4_identical_to_unclamped']}**. The floor tested instead keeps every MLP layer at ≥ R bits.\n")
for r, u in (("3.0", "3"), ("4.0", "4")):
    ks = [f"plain_uniform_{u}", f"plain_empirical_rd_{r}"] + [f"{x}_{r}" for x in ("c1a_mlp_floor", "c1b_c4_fisher", "c1c_true_fisher", "hadamard_rd", "gptq_rd")]; P(f"### R = {r[0]}\n"); table("qwen3", ["plain_fp16"] + ks); pairs("qwen3", [(k, f"plain_uniform_{u}") for k in ks[1:6]] + [(f"gptq_rd_{r}", f"gptq_uniform_{u}")]); 
    P("Average bits: " + "; ".join(f"{k}: " + ", ".join(f"{a} {b:.2f}" for a, b in get("qwen3", k)["avg_bits_by_op"].items()) for k in ks[1:5]) + "\n")
P("Fisher comparison: " + json.dumps(j(f"{O}/c1_fisher_comparison.json")) + "\n")
P("## C2. Hadamard accuracy and size-matched entropy-rate\n")
for m in N:
    P(f"### {N[m]}\n"); ks = [f"plain_empirical_rd_{r}" for r in ("3.0", "3.5", "4.0")]; table(m, ["plain_fp16", "plain_uniform_3", "hadamard_uniform_3", "plain_empirical_rd_3.0", "hadamard_rd_3.0", "plain_uniform_4", "hadamard_uniform_4", "plain_empirical_rd_4.0", "hadamard_rd_4.0"]); pairs(m, [("hadamard_uniform_3", "plain_uniform_3"), ("hadamard_rd_3.0", "hadamard_uniform_3"), ("hadamard_uniform_4", "plain_uniform_4"), ("hadamard_rd_4.0", "hadamard_uniform_4")]); P("| Target rANS bpp | Entropy-rate rANS bpp | Plain WT2 | Entropy WT2 | Change | Plain C4 | Entropy C4 | Change |"); P("|" + "---|" * 8)
    for r in ("3.0", "3.5", "4.0"): a, b = FI[m][f"empirical_rd_{r}"], S[f"{m}/entropy_matched_{r}"]; P(f"| {a['rans_eff_bpp']:.4f} | {b['rans_eff_bpp']:.4f} | {a['wt2_ppl']:.3f} | {b['wt2_ppl']:.3f} | {100*(b['wt2_ppl']/a['wt2_ppl']-1):+.1f}% | {a['c4_ppl']:.3f} | {b['c4_ppl']:.3f} | {100*(b['c4_ppl']/a['c4_ppl']-1):+.1f}% |")
    P(""); table(m, ["entropy_matched_3.0", "entropy_matched_3.5"]); pairs(m, [("hadamard_rd_3.0", "plain_uniform_3"), ("hadamard_rd_4.0", "plain_uniform_4"), ("hadamard_rd_3.0", "plain_empirical_rd_3.0"), ("hadamard_rd_4.0", "plain_empirical_rd_4.0"), ("entropy_matched_3.0", "plain_empirical_rd_3.0"), ("entropy_matched_3.0", "plain_uniform_3")])
P("## C3. GPTQ\n")
for m in N:
    P(f"### {N[m]}\n"); table(m, ["plain_fp16"] + [f"gptq_uniform_{b}" for b in (2, 3, 4)] + [f"gptq_rd_{r}" for r in ("2.5", "3.0", "3.5", "4.0")]); pairs(m, [("gptq_rd_3.0", "gptq_uniform_3"), ("gptq_rd_4.0", "gptq_uniform_4"), ("gptq_uniform_3", "plain_uniform_3"), ("gptq_uniform_4", "plain_uniform_4")])
    P("GPTQ distortion ÷ round-to-nearest:\n"); P("| Bits | Raw output error | Fisher/KL | GPTQ entropy (bits) | Layers worse than RTN |"); P("|" + "---|" * 5)
    for b, g in j(f"{O}/c3_gptq_gain_{m}.json").items(): P(f"| {b} | {g['local']:.3f} | {g['fisher']:.3f} | {g['entropy']:.3f} | {g['layers_worse_than_rtn']} |")
    P("")
P("## C4. Drift by depth and bootstrap intervals\n"); D = j(f"{O}/activation_drift.json"); P("Relative hidden-state change after the first, middle and last block (8 WT2 test chunks).\n"); P("| Model | Run | Frobenius first | middle | last | Median token first | middle | last |"); P("|" + "---|" * 8)
for k, v in D.items():
    if "layer_types" in k: continue
    x, y = v["frobenius"], v["median_token"]; i = len(x) // 2; P(f"| {k.split('/')[0]} | {k.split('/')[1]} | {x[0]:.3f} | {x[i]:.3f} | {x[-1]:.3f} | {y[0]:.3f} | {y[i]:.3f} | {y[-1]:.3f} |")
P("\nPaired bootstrap on per-chunk NLL (64 chunks, 10,000 resamples). Negative means the first run is better.\n"); P("| Model | Comparison | Data | PPL change | 95% interval | Excludes zero | Chunks better |"); P("|" + "---|" * 7)
for k, v in {**j(f"{O}/bootstrap_ci.json"), **(j(f"{O}/bootstrap_ci_hadamard.json") if os.path.exists(f"{O}/bootstrap_ci_hadamard.json") else {})}.items(): m, a, b, d = k.split("|"); P(f"| {N[m]} | {a} − {b} | {d.upper()} | {v['ppl_change_pct']:+.2f}% | [{v['pct_lo']:+.2f}%, {v['pct_hi']:+.2f}%] | {'yes' if v['excludes_zero'] else 'no'} | {v['chunks_better']}/{v['n']} |")
open(f"{O}/phase_c_results.md", "w").write("\n".join(out) + "\n"); print("REPORT_DONE", len(out), "lines")
