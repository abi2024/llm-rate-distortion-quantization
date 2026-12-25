"""Phase C plots: plots 1-4 redrawn with the final numbers, plus plot 5 (drift by depth). Writes to plots/phase_c; the Phase B plots are untouched."""
import json, os, re
SRC = open("/workspace/ee127_rd_quant/scripts/generate_plots.py").read()
def sub(a, b):
    global SRC
    assert SRC.count(a) == 1, (SRC.count(a), a[:60]); SRC = SRC.replace(a, b)
sub('OUT = f"{ROOT}/plots"', 'OUT = f"{ROOT}/plots/phase_c"')
# plot 3: drop the Gaussian and Huffman lines, use the size-matched entropy points, add GPTQ
sub('raw, F, had, ent = runs(m, ""), runs(m, "_fisher"), runs(m, "_hadamard"), runs(m, "_entropy_rd")', 'raw, F, had, ent = runs(m, ""), runs(m, "_fisher"), runs(m, "_hadamard"), {}\n        G = {k.split("/")[1]: v for k, v in PC.items() if k.startswith(m)}')
i = SRC.index('("Fisher Gaussian, fixed"'); j = SRC.index('("Fisher empirical, fixed"'); SRC = SRC[:i] + SRC[j:]
i = SRC.index('("Fisher empirical + Huffman"'); j = SRC.index('("Fisher empirical + rANS"'); SRC = SRC[:i] + SRC[j:]
i = SRC.index('        if ent: S.append('); j = SRC.index('\n', i)
SRC = SRC[:i] + '''        S.append(("Entropy-rate Fisher + rANS", [G[f"entropy_matched_{t}"] for t in ("3.0", "3.5", "4.0")], "rans", "#CC79A7", "*", "-", True))
        S.append(("Uniform GPTQ + rANS", [G[f"gptq_uniform_{b}"] for b in (2, 3, 4)], "rans", "#000000", "^", ":", False))
        S.append(("Fisher + GPTQ + rANS", [G[f"gptq_rd_{t}"] for t in ("2.5", "3.0", "3.5", "4.0")], "rans", "#000000", "^", "-", True))''' + SRC[j:]
i = SRC.index('                a.plot([e["rans_eff_bpp"], u["fixed_eff_bpp"]]'); j = SRC.index('            else: a.set_xlabel', i); SRC = SRC[:i] + SRC[j:]
sub('u, e = F["uniform_3"], F["empirical_rd_3.5"]', 'pass')
sub('"Fisher allocation with rANS gives lower perplexity at fewer bits (lower left is better)"', '"Perplexity against true size, all coded with rANS unless fixed (lower left is better)"')
PLOT5 = '''
def plot5():
    D = json.load(open(f"{ROOT}/artifacts/phase_c/activation_drift.json")); fig, ax = plt.subplots(1, 2, figsize=(13.33, 7.5), sharey=True)
    C = [("uniform_3", "Uniform 3-bit", "#444444", "o", "--"), ("empirical_rd_2.5", "Fisher R = 2.5", "#D55E00", "^", "-"), ("empirical_rd_3.0", "Fisher R = 3", "#0072B2", "s", "-"), ("empirical_rd_4.0", "Fisher R = 4", "#009E73", "D", "-")]
    for a, m in zip(ax, MODELS):
        for k, lab, c, mk, ls in C:
            y = D[f"{m}/{k}"]["median_token"]; a.plot(range(len(y)), y, color=c, marker=mk, ls=ls, lw=2, ms=7, label=lab); a.plot(range(len(y)), D[f"{m}/{k}"]["frobenius"], color=c, ls=(0, (1, 1.5)), lw=1.6, alpha=.75)
        a.set_yscale("log"); a.set_title(NAME[m]); a.set_xlabel("Block"); a.set_yticks([.03, .1, .3, 1], ["3%", "10%", "30%", "100%"]); a.minorticks_off()
    ax[0].set_ylabel("Hidden-state change from FP16")
    h, l = ax[0].get_legend_handles_labels(); h.append(Line2D([], [], color="#777777", ls=(0, (1, 1.5)), lw=1.6)); l.append("dotted: Frobenius norm (solid: median token)")
    fig.legend(h, l, loc="outside lower center", ncol=3); fig.suptitle("How quantization error builds up with depth", x=.01, ha="left", fontsize=22); save(fig, "plot5_compounding_drift")

'''
sub("\nbad = 0\n", PLOT5 + "\nbad = 0\n"); sub("(plot1, plot2, plot3, plot4)", "(plot1, plot2, plot3, plot4, plot5)")
PC = json.load(open("/workspace/ee127_rd_quant/artifacts/phase_c/results_phase_c.json"))
exec(compile(SRC, "generate_plots_c", "exec"))
