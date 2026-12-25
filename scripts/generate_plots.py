"""Phase B4: four presentation figures (13.33 x 7.5 in), PNG 300 dpi + SVG. Uses whatever results exist; reads every number from saved files."""
import json, os, statistics as st, sys, traceback
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, torch
from matplotlib.colors import BoundaryNorm, ListedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
ROOT = "/workspace/ee127_rd_quant"; OUT = f"{ROOT}/plots"; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 18, "axes.titlesize": 20, "axes.labelsize": 18, "xtick.labelsize": 16, "ytick.labelsize": 16, "legend.fontsize": 16, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "legend.frameon": False, "svg.fonttype": "none", "figure.constrained_layout.use": True, "savefig.dpi": 300})
NAME = {"qwen3": "Qwen3-1.7B", "lfm3": "LFM3-1.7B"}; MODELS = ("qwen3", "lfm3"); BITS = (2, 3, 4, 5, 6, 8)
OPC = {"gqa_attn": "#CC79A7", "conv": "#0072B2", "swa": "#56B4E9", "global_attn": "#009E73", "gate_proj": "#D55E00", "mlp": "#8C8C8C"}
OPN = {"gqa_attn": "attention", "conv": "conv", "swa": "sliding\nattn", "global_attn": "global\nattn", "gate_proj": "attn\ngate", "mlp": "MLP"}
def js(p): return json.load(open(p)) if os.path.exists(p) else None
def runs(m, kind):
    for d in ("artifacts", "results"):
        r = js(f"{ROOT}/{d}/results_{m}{kind}.json")
        if r: return r["runs"]
    return {}
def save(fig, name):
    for e in ("png", "svg"): fig.savefig(f"{OUT}/{name}.{e}")
    plt.close(fig); print("PLOT", name, flush=True)


def plot1():
    pts = []
    for m in MODELS:
        L = torch.load(f"{ROOT}/artifacts/rd_stats_{m}.pt", weights_only=False)["layers"]
        for n, r in L.items():
            for b in (2, 4, 8):
                s = r["n_params"] * r["w_sens"] * r["sigma2"]; p = r["predicted_bennett_mse"][b]
                pts.append((m, n, b, r["kurtosis_raw"], p / s, p * 4 ** (b - r["entropies"][b]) / s, r["D"][b] / s))
    pts.sort(key=lambda t: t[3]); norm = LogNorm(3, 60)
    fig, ax = plt.subplots(1, 2, figsize=(13.33, 7.5), sharex=True, sharey=True); rng = np.random.default_rng(0)
    lim = (min(t[4] for t in pts) / 3, 3)
    for a, col, title in ((ax[0], 4, "Rate = fixed bits b"), (ax[1], 5, "Rate = measured entropy H")):
        a.plot(lim, lim, "--", color="#555555", lw=1.5, zorder=1)
        for m, mk in (("qwen3", "o"), ("lfm3", "^")):
            q = [t for t in pts if t[0] == m]; jit = 10 ** rng.uniform(-.12, .12, len(q)) if col == 4 else 1.0
            sc = a.scatter(np.array([t[col] for t in q]) * jit, [t[6] for t in q], c=[t[3] for t in q], cmap="viridis_r", norm=norm, marker=mk, s=42, lw=.3, edgecolor="white", zorder=2)
        o = [t for t in pts if t[1].endswith("conv.out_proj") and t[3] > 10]
        if col == 5: a.scatter([t[col] for t in o], [t[6] for t in o], s=130, facecolor="none", edgecolor="#D55E00", lw=1.8, zorder=3)
        a.set(xscale="log", yscale="log", xlim=lim, ylim=lim, title=title, xlabel="Bennett-predicted distortion (normalised)")
        for b in (2, 4, 8):
            r = st.median(t[6] / t[col] for t in pts if t[2] == b); x = st.median(t[col] for t in pts if t[2] == b); y = st.median(t[6] for t in pts if t[2] == b)
            a.annotate(f"{b}-bit: {r:.1f}×" if col == 4 else f"{b}-bit: {r:.2f}×", (x, y), xytext=(26, -34) if b != 2 else (-24, 0), textcoords="offset points", fontsize=18, ha="left" if b != 2 else "right", va="center")
    ax[0].set_ylabel("Measured distortion (normalised)")
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color="#444444", ms=8, label="Qwen3 layer"), Line2D([], [], marker="^", ls="", color="#444444", ms=8, label="LFM3 layer"),
                          Line2D([], [], marker="o", ls="", mfc="none", mec="#D55E00", mew=1.8, ms=12, label="LFM3 conv.out_proj, kurtosis > 10"), Line2D([], [], ls="--", color="#555555", label="theory = measured")], loc="outside lower center", ncol=4, handletextpad=.4, columnspacing=1.4)
    cb = fig.colorbar(sc, ax=ax, pad=.01, aspect=30); cb.set_ticks([3, 5, 10, 20, 60], labels=["3", "5", "10", "20", "60"]); cb.minorticks_off(); cb.set_label("Weight kurtosis (3 = Gaussian)")
    fig.suptitle("Gaussian theory looks 2–4× off at fixed bits, but nearly fits at the entropy rate", x=.01, ha="left", fontsize=22)
    save(fig, "plot1_bennett_audit")


def plot2():
    slots = {"qwen3": [("q", "self_attn.q_proj"), ("k", "self_attn.k_proj"), ("v", "self_attn.v_proj"), ("o", "self_attn.o_proj"), ("gate", "mlp.gate_proj"), ("up", "mlp.up_proj"), ("down", "mlp.down_proj")],
             "lfm3": [("in", "conv.in_proj"), ("out", "conv.out_proj"), ("q", "self_attn.q_proj"), ("k", "self_attn.k_proj"), ("v", "self_attn.v_proj"), ("o", "self_attn.o_proj"), ("gate", "self_attn.gate_proj"), ("w1", "feed_forward.w1"), ("w3", "feed_forward.w3"), ("w2", "feed_forward.w2")]}
    cmap = ListedColormap(plt.get_cmap("Blues")(np.linspace(.22, 1, 6))); norm = BoundaryNorm(range(7), 6); idx = {b: i for i, b in enumerate(BITS)}
    fig, ax = plt.subplots(2, 2, figsize=(13.33, 7.5), gridspec_kw=dict(height_ratios=[1.45, 1]))
    for j, m in enumerate(MODELS):
        F, Rw = runs(m, "_fisher")["empirical_rd_3.0"], runs(m, "")["empirical_rd_3.0"]; a = ax[0, j]; nl = 28 if m == "qwen3" else 24
        tag = {n: r["sub_tag"] for n, r in torch.load(f"{ROOT}/artifacts/rd_stats_{m}_fisher.pt", weights_only=False)["layers"].items()}
        M = np.full((len(slots[m]), nl), np.nan)
        for i, (_, s) in enumerate(slots[m]):
            for l in range(nl):
                k = f"model.layers.{l}.{s}"
                if k in F["bits"]: M[i, l] = idx[F["bits"][k]]
        assert np.isfinite(M).sum() == len(F["bits"])
        im = a.imshow(M, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest"); a.set_facecolor("white")
        a.set_yticks(range(len(slots[m])), [s for s, _ in slots[m]]); a.set_xticks(range(0, nl, 4)); a.set_xlabel("Layer"); a.spines[:].set_visible(False); a.tick_params(length=0); a.tick_params(axis="y", pad=20)
        for i, (_, s) in enumerate(slots[m]):                                   # operator strip beside the rows
            t = list(dict.fromkeys(tag[k] for k in tag if k.endswith(s))); w = 1.0 / len(t)
            for c, op in enumerate(t): a.add_patch(Rectangle((-1.75 + c * w, i - .5), w, 1, color=OPC[op], clip_on=False, lw=0))
        a.set_title(f"{NAME[m]}: bits per layer at R = 3")
        b = ax[1, j]; ops = list(F["avg_bits_by_op"]) if m == "qwen3" else ["conv", "swa", "global_attn", "gate_proj", "mlp"]; x = np.arange(len(ops))
        r = [Rw["avg_bits_by_op"][o] for o in ops]; f = [F["avg_bits_by_op"][o] for o in ops]
        b.bar(x - .2, r, .38, color="white", edgecolor=[OPC[o] for o in ops], hatch="///", lw=1.5); b.bar(x + .2, f, .38, color=[OPC[o] for o in ops])
        for xx, v in list(zip(x - .2, r)) + list(zip(x + .2, f)): b.text(xx, v + .08, f"{v + 1e-3:.1f}", ha="center", fontsize=16)
        b.set_xticks(x, [OPN[o] for o in ops]); b.set_ylim(0, 6.2); b.set_yticks([0, 2, 4]); b.set_xlim(-.6, len(ops) - .4)
        b.set_title("Average bits by operator" if m == "qwen3" else "Raw error starved LFM3 attention at 2 bits", fontsize=18)
    ax[1, 0].set_ylabel("Average bits")
    ax[1, 0].legend(handles=[Patch(fc="white", ec="#444444", hatch="///", label="raw error $D$"), Patch(fc="#444444", label="Fisher / KL")], loc="upper right", ncol=2, borderaxespad=0)
    cb = fig.colorbar(im, ax=ax[0, :], pad=.01, aspect=18, ticks=np.arange(6) + .5); cb.set_ticklabels(BITS); cb.set_label("Bits"); cb.ax.tick_params(length=0)
    fig.suptitle("Fisher allocation ends the 2-bit starvation of LFM3 attention", x=.01, ha="left", fontsize=22)
    save(fig, "plot2_architecture_fingerprint")


def plot3():
    fig, ax = plt.subplots(2, 2, figsize=(13.33, 7.5), sharex=True, sharey="row"); H = {}; caps = {0: 1000.0, 1: 1000.0}
    for j, m in enumerate(MODELS):
        raw, F, had, ent = runs(m, ""), runs(m, "_fisher"), runs(m, "_hadamard"), runs(m, "_entropy_rd")
        U = [F[f"uniform_{b}"] for b in (2, 3, 4)]; T = ("2.25", "2.5", "3.0", "3.5", "4.0"); E = [F[f"empirical_rd_{t}"] for t in T]
        S = [("Uniform, fixed", U, "fixed", "#444444", "o", "-", True), ("Uniform + rANS", U, "rans", "#444444", "o", ":", False),
             ("Raw error $D$, fixed", [raw[f"empirical_rd_{t}"] for t in T], "fixed", "#A6761D", "X", "--", True), ("Fisher Gaussian, fixed", [F[f"gaussian_rwf_{t}"] for t in T], "fixed", "#56B4E9", "v", "-", True),
             ("Fisher empirical, fixed", E, "fixed", "#0072B2", "s", "-", True), ("Fisher empirical + Huffman", E, "huffman", "#0072B2", "D", "--", False), ("Fisher empirical + rANS", E, "rans", "#D55E00", "s", "-", True)]
        if had: S.append(("Hadamard + Fisher + rANS", [had[f"empirical_rd_{t}"] for t in T[1:] if f"empirical_rd_{t}" in had], "rans", "#009E73", "P", "-", True))
        if ent: S.append(("Entropy-rate Fisher + rANS", [v for k, v in ent.items() if k != "fp16"], "rans", "#CC79A7", "*", "-", True))
        for i, d in enumerate(("wt2", "c4")):
            a = ax[i, j]; a.set_yscale("log"); fp = F["fp16"][f"{d}_ppl"]; a.axhline(fp, color="#888888", lw=1.2, ls=(0, (1, 2))); cap = caps[i]
            for lab, R, k, c, mk, ls, fill in S:
                x = np.array([r[f"{k}_eff_bpp"] for r in R]); y = np.array([r[f"{d}_ppl"] for r in R]); v = y <= cap * .7
                a.plot(x, y, ls=ls, color=c, lw=1.8, alpha=.9, zorder=2); h, = a.plot(x[v], y[v], mk, color=c, ms=13 if mk == "*" else 8.5, mfc=c if fill else "white", mew=1.6, zorder=3)
                H.setdefault(lab, Line2D([], [], color=c, ls=ls, marker=mk, ms=13 if mk == "*" else 8.5, mfc=c if fill else "white", mew=1.6, lw=1.8))
            a.set_ylim(8 if d == "wt2" else 13, cap); a.set_xlim(.9, 4.35); a.set_yticks([10, 100, 1000] if d == "wt2" else [20, 100, 1000], ["10", "100", "1k"] if d == "wt2" else ["20", "100", "1k"]); a.minorticks_off()
            if i == 0:
                a.set_title(NAME[m]); u, e = F["uniform_3"], F["empirical_rd_3.5"]
                a.plot([e["rans_eff_bpp"], u["fixed_eff_bpp"]], [e["wt2_ppl"], u["wt2_ppl"]], "o", mfc="none", mec="black", mew=1.6, ms=19, zorder=4)
                note = f"PPL {e['wt2_ppl']:.1f} at {e['rans_eff_bpp']:.2f} bits\nPPL {u['wt2_ppl']:.1f} at {u['fixed_eff_bpp']:.3f} bits"
                a.text(.94, 11.5, "Circled:\n" + note, fontsize=16, va="bottom") if m == "qwen3" else a.text(4.33, 21, note.replace(" bits", " b"), fontsize=16, va="bottom", ha="right")
            else: a.set_xlabel("Effective bits per weight, all overhead included")
        ax[1, j].text(.94, F["fp16"]["c4_ppl"] * 1.04, "FP16", fontsize=16, color="#555555", va="bottom")
    ax[0, 0].set_ylabel("WikiText-2 PPL"); ax[1, 0].set_ylabel("C4 PPL")
    fig.legend(H.values(), H.keys(), loc="outside lower center", ncol=3, columnspacing=1.6, handlelength=2.4)
    fig.suptitle("Fisher allocation with rANS gives lower perplexity at fewer bits (lower left is better)", x=.01, ha="left", fontsize=22)
    save(fig, "plot3_rd_frontier")


def plot4():
    fig, ax = plt.subplots(1, 2, figsize=(13.33, 7.5), sharey=True); K = [("fixed", "Fixed width", "#BDBDBD", ""), ("huffman", "Huffman", "#56B4E9", "//"), ("rans", "rANS (verified bitstream)", "#D55E00", ""), ("shannon", "Shannon entropy", "#333333", "")]
    for a, m in zip(ax, MODELS):
        F = runs(m, "_fisher")
        for i, (k, lab, c, h) in enumerate(K):
            y = [F[f"uniform_{b}"][f"{k}_eff_bpp"] for b in (2, 3, 4)]; x = np.arange(3) * 1.12 + (i - 1.5) * .25
            a.bar(x, y, .24, color=c, hatch=h, edgecolor="white", label=lab)
            for xx, v in zip(x, y): a.text(xx, v + .05, f"{v:.3f}" if k == "fixed" else f"{v:.2f}", ha="center", fontsize=14)
        a.set_xticks(np.arange(3) * 1.12, ["2-bit", "3-bit", "4-bit"]); a.set_title(NAME[m]); a.set_ylim(0, 5.4); a.set_yticks(range(5)); u = F["uniform_2"]
        a.annotate(f"Huffman pays +{u['huffman_eff_bpp'] - u['shannon_eff_bpp']:.2f}:\nno code is shorter than 1 bit", (-.125, u["huffman_eff_bpp"] + .33), xytext=(-.48, 4.0), fontsize=18, va="bottom", arrowprops=dict(arrowstyle="-", color="#444444", lw=1.2, relpos=(.12, 0)))
    ax[0].set_ylabel("Effective bits per weight\n(includes 0.125 for scales, plus tables)")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=4)
    fig.suptitle("rANS reaches the entropy limit; Huffman falls short, most at 2 bits", x=.01, ha="left", fontsize=22)
    save(fig, "plot4_kraft_huffman_rans")


bad = 0
for f in (plot1, plot2, plot3, plot4):
    try: f()
    except Exception: bad += 1; print("PLOT_FAILED", f.__name__); traceback.print_exc()
print("PLOTS_DONE failed", bad); sys.exit(bad > 0)
