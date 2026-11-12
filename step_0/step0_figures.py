"""Step 0 figures: training curves, model quality/size, parameter split, latency LUT, budget fit,
calibration lengths, and the base-model architecture diagram.

Reads only files in step_0/results (no TensorFlow needed) and writes PNG (300 dpi) + PDF + SVG
to step_0/results/figures/.

    python step0_figures.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = RES / "figures"
MODELS = ["tinystories-1m", "tinystories-3m", "tinystories-8m"]
LABEL = {"tinystories-1m": "1M", "tinystories-3m": "3M", "tinystories-8m": "8M"}

# validated default categorical palette, fixed order (slot 1..4), light surface
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
COLOR = dict(zip(MODELS, SERIES))
BLUE_RAMP = ["#86b6ef", "#3987e5", "#256abf", "#104281"]  # sequential (ordinal) blue

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
    "axes.labelcolor": INK2, "axes.edgecolor": "#bdbcb6", "axes.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "legend.fontsize": 8.5,
})


def save(fig, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def read_csv(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def bars(ax, x, h, color, width, label=None):
    """Thin bars, 2px surface gap between neighbours, rounded look via a light edge."""
    return ax.bar(x, h, width=width, color=color, edgecolor=SURFACE, linewidth=1.5, label=label, zorder=3)


summ = json.loads((RES / "reports" / "pretraining_summary.json").read_text())
budget = read_csv(RES / "reports" / "budget_check.csv")


# --------------------------------------------------------------------- 1. training curves
def fig_training():
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for m in MODELS:
        log = read_csv(RES / "models" / m / "train_log.csv")
        steps = [0] + [(int(r["epoch"]) + 1) * 1000 for r in log]
        val = [summ[m]["heldout_loss_before"]] + [float(r["val_loss"]) for r in log]
        tr_steps = [(int(r["epoch"]) + 1) * 1000 for r in log]
        tr = [float(r["loss"]) for r in log]
        ax.plot(steps, val, color=COLOR[m], lw=2, marker="o", ms=4, label=f"{LABEL[m]} validation", zorder=4)
        ax.plot(tr_steps, tr, color=COLOR[m], lw=1.4, ls="--", alpha=0.8, label=f"{LABEL[m]} training (epoch mean)")
        ax.annotate(f"{LABEL[m]}  {val[-1]:.3f}", (steps[-1], val[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=INK)
    ax.set_yscale("log")
    ax.set_yticks([1.4, 1.6, 2, 3, 4, 6, 8])
    ax.set_yticklabels(["1.4", "1.6", "2", "3", "4", "6", "8"])
    ax.minorticks_off()
    ax.set_xlabel("training step")
    ax.set_ylabel("cross-entropy loss [nats/token, log scale]")
    ax.set_xlim(-300, 23500)
    ax.set_title("Pre-training on TinyStories: loss per 1,000 steps", loc="left")
    h, lab = ax.get_legend_handles_labels()
    order = [0, 2, 4, 1, 3, 5]  # column 1 = validation, column 2 = training
    ax.legend([h[i] for i in order], [lab[i] for i in order], ncol=2, loc="upper right")
    save(fig, "fig1_training_curves")


# --------------------------------------------------------------------- 2. quality + size
def fig_quality_size():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"wspace": 0.35})
    x = np.arange(len(MODELS))
    ppl = [summ[m]["heldout_ppl_after"] for m in MODELS]
    bars(a, x, ppl, [COLOR[m] for m in MODELS], 0.55)
    for i, v in enumerate(ppl):
        a.text(i, v + 0.1, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5)
    a.set_xticks(x, [f"{LABEL[m]}\n({summ[m]['config']['n_params'] / 1e6:.2f}M)" for m in MODELS])
    a.set_xlabel("model (parameters)")
    a.set_ylabel("held-out perplexity (lower is better)")
    a.set_title("A. Quality after pre-training", loc="left")
    a.set_ylim(0, 7.5)
    a.grid(axis="x", visible=False)

    bits = [32, 8, 4, 3]
    w = 0.2
    for j, bt in enumerate(bits):
        vals = [float(next(r["storage_MB"] for r in budget if r["model"] == m and r["weight_bits"] == str(bt)))
                for m in MODELS]
        bars(b, x + (j - 1.5) * w, vals, BLUE_RAMP[3 - j], w, label=f"{'FP32' if bt == 32 else f'INT{bt}'}")
    b.axhline(6.0, color=INK2, lw=1, ls=(0, (4, 3)), zorder=2, label="MCU budget F = 6 MiB")
    b.set_yscale("log")
    b.set_yticks([0.5, 1, 2, 5, 10, 30])
    b.set_yticklabels(["0.5", "1", "2", "5", "10", "30"])
    b.minorticks_off()
    b.set_xticks(x, [LABEL[m] for m in MODELS])
    b.set_ylabel("model file size [MiB, log scale]")
    b.set_title("B. Storage by uniform weight bit-width", loc="left")
    b.set_ylim(0.4, 90)
    b.legend(ncol=3, loc="upper left", fontsize=7.8)
    b.grid(axis="x", visible=False)
    save(fig, "fig2_quality_and_storage")


# --------------------------------------------------------------------- 3. parameter split
def fig_params():
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    parts = ["embedding (tied)", "attention", "MLP (SwiGLU)", "RMSNorm (<0.1%)"]
    for i, m in enumerate(MODELS):
        c = summ[m]["config"]
        d, L, h, V = c["dim"], c["n_layers"], c["hidden_dim"], c["vocab_size"]
        vals = [V * d, L * 4 * d * d, L * 3 * d * h, (2 * L + 1) * d]
        left = 0
        for j, v in enumerate(vals):
            ax.barh(i, v / 1e6, left=left, color=SERIES[j], edgecolor=SURFACE, linewidth=1.5, height=0.55,
                    label=parts[j] if i == 0 else None, zorder=3)
            if v / 1e6 > 0.45:  # label only segments wide enough to hold the text
                ax.text(left + v / 2e6, i, f"{100 * v / sum(vals):.0f}%", ha="center", va="center", fontsize=8,
                        color="white" if j in (0, 1) else INK)
            left += v / 1e6
        ax.text(left + 0.08, i, f"{sum(vals) / 1e6:.2f}M", va="center", fontsize=8.5)
    ax.set_yticks(range(len(MODELS)), [LABEL[m] for m in MODELS])
    ax.invert_yaxis()
    ax.set_xlabel("parameters [millions]")
    ax.set_xlim(0, 8.6)
    ax.set_title("Where the parameters are", loc="left")
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.08), fontsize=8)
    ax.grid(axis="y", visible=False)
    save(fig, "fig3_parameter_breakdown")


# --------------------------------------------------------------------- 4. latency LUT
def fig_lut():
    devs = [("kaggle_cpu", "Kaggle CPU (x86, gcc)"), ("local_pc", "Local PC (x86, zig cc)")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.2), gridspec_kw={"wspace": 0.32})
    bits = [32, 8, 4, 3]
    x = np.arange(len(bits))
    w = 0.36
    for j, (dev, lab) in enumerate(devs):
        k = {(r["op"], r["bits"], r["a"], r["b"], r["c"]): float(r["median_us"])
             for r in read_csv(RES / "latency_lut" / f"lut_{dev}_kernels.csv")}
        v = [k[("matvec", str(bt), "256", "704", "0")] for bt in bits]
        bars(a, x + (j - 0.5) * w, v, SERIES[j], w, label=lab)
        for xi, vi in zip(x + (j - 0.5) * w, v):
            a.text(xi, vi + 3, f"{vi:.0f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
    a.set_xticks(x, ["FP32", "INT8", "INT4", "INT3"])
    a.set_ylabel("latency per call [µs]")
    a.set_title("A. One matvec, 256→704 (8M w1)", loc="left")
    a.legend(loc="upper center", fontsize=8)
    a.set_ylim(0, 310)
    a.grid(axis="x", visible=False)

    k = {(r["op"], r["bits"], r["a"], r["b"], r["c"]): float(r["median_us"])
         for r in read_csv(RES / "latency_lut" / "lut_kaggle_cpu_kernels.csv")}
    ctxs = [32, 64, 128, 256]
    for j, kv in enumerate([32, 8, 4]):
        v = [k[("attention", str(kv), "8", "32", str(c))] for c in ctxs]
        b.plot(ctxs, v, color=SERIES[j], lw=2, marker="o", ms=5, label=f"KV {'FP32' if kv == 32 else f'INT{kv}'}")
        b.annotate(f"{v[-1]:.0f}", (ctxs[-1], v[-1]), xytext=(5, 0), textcoords="offset points",
                   va="center", fontsize=8)
    b.set_xscale("log", base=2)
    b.set_xticks(ctxs, [str(c) for c in ctxs])
    b.minorticks_off()
    b.set_xlabel("cached tokens (context)")
    b.set_ylabel("latency per decode step [µs]")
    b.set_title("B. Attention, 8 heads x 32 (Kaggle CPU)", loc="left")
    b.legend(loc="upper left")
    save(fig, "fig4_latency_lut")


# --------------------------------------------------------------------- 5. budget fit (MCU-class)
def fig_budget():
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    combos = [("32", "256", "KV FP32, 256 tok"), ("8", "256", "KV INT8, 256 tok"),
              ("4", "256", "KV INT4, 256 tok"), ("8", "64", "KV INT8, 64-tok window")]
    x = np.arange(len(MODELS))
    w = 0.2
    for j, (kv, ctx, lab) in enumerate(combos):
        v = [float(next(r["ram_KB"] for r in budget if r["device"] == "esp32s3" and r["model"] == m
                        and r["weight_bits"] == "4" and r["kv_bits"] == kv and r["context"] == ctx)) for m in MODELS]
        bars(ax, x + (j - 1.5) * w, v, SERIES[j], w, label=lab)
    ax.axhline(320, color=INK2, lw=1, ls=(0, (4, 3)), zorder=2, label="MCU budget S = 320 KiB")
    ax.set_yscale("log")
    ax.set_yticks([50, 100, 200, 320, 500, 1000, 2000, 5000])
    ax.set_yticklabels(["50", "100", "200", "320", "500", "1k", "2k", "5k"])
    ax.set_ylim(40, 20000)
    ax.minorticks_off()
    ax.set_xticks(x, [LABEL[m] for m in MODELS])
    ax.set_xlabel("model (INT4 weights in flash, RAM = KV cache + run-time buffers)")
    ax.set_ylabel("inference RAM [KiB, log scale]")
    ax.set_title("RAM against the MCU-class budget", loc="left")
    ax.legend(ncol=3, loc="upper left", fontsize=8)
    ax.grid(axis="x", visible=False)
    save(fig, "fig5_mcu_ram_budget")


# --------------------------------------------------------------------- 6. calibration lengths
def fig_calib():
    c = np.load(RES / "data" / "calibration.npz")
    L = c["lengths"]
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    n, _, _ = ax.hist(L, bins=np.arange(96, 264, 16), color=SERIES[0], edgecolor=SURFACE, linewidth=1.5, zorder=3)
    ax.set_ylim(0, n.max() * 1.25)
    ax.set_xlim(90, 262)
    ax.axvline(L.mean(), color=INK2, lw=1, ls=(0, (4, 3)))
    ax.text(L.mean() - 3, n.max() * 1.15, f"mean {L.mean():.0f}", ha="right", fontsize=8, color=INK2)
    ax.text(248, n.max() * 1.03, f"{int((L == 256).sum())} cut at 256", ha="center", fontsize=8, color=INK2)
    ax.set_xlabel("tokens per calibration story (BOS included, cut at 256)")
    ax.set_ylabel("stories")
    ax.set_title(f"Calibration set: {len(L)} held-out TinyStories stories", loc="left")
    ax.grid(axis="x", visible=False)
    save(fig, "fig6_calibration_lengths")


# --------------------------------------------------------------------- 7. architecture diagram
def box(ax, x, y, w, h, text, fc, ec="#9a9993", tc=INK, fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fc, ec=ec, lw=1))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=tc, weight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1, style="-|>", color=INK2, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=10, color=color, lw=1,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}"))


def fig_architecture():
    fig = plt.figure(figsize=(9.6, 7.4))
    ax = fig.add_axes([0, 0, 0.56, 1])
    ax.set_xlim(0, 6)
    ax.set_ylim(0, 13)
    ax.axis("off")
    ATT, MLP, NRM, EMB = "#dbe8fa", "#fde3d6", "#eeede9", "#d6f1e6"
    cx = 2.6
    box(ax, cx, 12.4, 3.4, 0.55, "token ids  (≤ 256 tokens, BOS = 1)", "white")
    box(ax, cx, 11.5, 3.4, 0.6, "token embedding   V × d   (V = 2,048)", EMB, bold=True)
    arrow(ax, cx, 12.12, cx, 11.8)
    # repeated block frame
    ax.add_patch(FancyBboxPatch((0.45, 1.75), 4.3, 9.15, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="none", ec=SERIES[0], lw=1.4, ls=(0, (5, 3))))
    ax.text(4.62, 10.5, "× N layers", ha="right", fontsize=9.5, color=SERIES[0], weight="bold")
    arrow(ax, cx, 11.2, cx, 10.38)
    box(ax, cx, 10.1, 2.6, 0.5, "RMSNorm  (ε = 1e-5)", NRM)
    arrow(ax, cx, 9.85, cx, 9.5)
    box(ax, 1.55, 9.2, 0.9, 0.5, "Wq  d→d", ATT)
    box(ax, 2.6, 9.2, 0.9, 0.5, "Wk  d→d", ATT)
    box(ax, 3.65, 9.2, 0.9, 0.5, "Wv  d→d", ATT)
    box(ax, 2.08, 8.4, 2.0, 0.45, "RoPE on q, k (pairs, θ=10⁴)", ATT, fs=7.8)
    arrow(ax, 1.55, 8.95, 1.7, 8.63)
    arrow(ax, 2.6, 8.95, 2.45, 8.63)
    box(ax, cx, 7.55, 3.4, 0.6, "causal multi-head attention\nh heads × 32,  softmax(qkᵀ/√32)·v", ATT, fs=8)
    arrow(ax, 2.08, 8.17, 2.08, 7.86)
    arrow(ax, 3.65, 8.95, 3.65, 7.86)
    box(ax, cx, 6.75, 1.3, 0.45, "Wo  d→d", ATT)
    arrow(ax, cx, 7.25, cx, 6.98)
    box(ax, cx, 6.05, 0.5, 0.5, "+", "white", fs=12)
    arrow(ax, cx, 6.52, cx, 6.3)
    ax.plot([cx, 0.75, 0.75, cx - 0.25], [10.75, 10.75, 6.05, 6.05], color=INK2, lw=1)
    arrow(ax, 0.76, 6.05, cx - 0.25, 6.05)
    ax.text(0.68, 8.4, "residual", rotation=90, ha="right", va="center", fontsize=7.5, color=INK2)
    arrow(ax, cx, 5.8, cx, 5.45)
    box(ax, cx, 5.2, 2.6, 0.5, "RMSNorm", NRM)
    box(ax, 1.95, 4.4, 1.2, 0.5, "W1  d→h_ff", MLP)
    box(ax, 3.25, 4.4, 1.2, 0.5, "W3  d→h_ff", MLP)
    arrow(ax, 2.3, 4.95, 2.05, 4.65)
    arrow(ax, 2.9, 4.95, 3.15, 4.65)
    box(ax, cx, 3.6, 2.6, 0.5, "SiLU(W1·x) ⊙ (W3·x)", MLP)
    arrow(ax, 1.95, 4.15, 2.3, 3.85)
    arrow(ax, 3.25, 4.15, 2.9, 3.85)
    box(ax, cx, 2.9, 1.5, 0.42, "W2  h_ff→d", MLP)
    arrow(ax, cx, 3.35, cx, 3.11)
    box(ax, cx, 2.15, 0.5, 0.5, "+", "white", fs=12)
    arrow(ax, cx, 2.69, cx, 2.4)
    ax.plot([cx + 0.25, 4.45, 4.45, cx + 0.25], [6.05, 6.05, 2.15, 2.15], color=INK2, lw=1)
    arrow(ax, 4.44, 2.15, cx + 0.25, 2.15)
    ax.text(4.53, 4.1, "residual", rotation=270, ha="left", va="center", fontsize=7.5, color=INK2)
    arrow(ax, cx, 1.9, cx, 1.6)
    box(ax, cx, 1.35, 2.6, 0.5, "final RMSNorm", NRM)
    arrow(ax, cx, 1.1, cx, 0.82)
    box(ax, cx, 0.55, 3.4, 0.55, "classifier = embeddingᵀ   d→V  (tied)", EMB)
    ax.plot([0.85, 0.3, 0.3, 0.85], [11.5, 11.5, 0.55, 0.55], color=SERIES[2], lw=1, ls=(0, (3, 2)))
    ax.text(0.22, 6.0, "same weights (tied)", rotation=90, ha="right", va="center", fontsize=7.5, color="#127a55")
    ax.text(cx, -0.05, "→ logits over 2,048 tokens", ha="center", fontsize=8, color=INK2)

    # right side: size table + export path
    r = fig.add_axes([0.57, 0.08, 0.42, 0.86])
    r.axis("off")
    r.set_xlim(0, 1)
    r.set_ylim(0, 1)
    r.text(0, 0.985, "Llama-style decoder (llama2.c layout)", fontsize=11.5, weight="bold", va="top")
    r.text(0, 0.94, "TensorFlow / Keras 3 · no biases · MHA (n_kv = n_heads)\nh_ff = 32·⌈(8d/3)/32⌉ · fp32 weights",
           fontsize=8.5, color=INK2, va="top")
    cols = ["", "1M", "3M", "8M"]
    rows = [("width d", "dim"), ("layers N", "n_layers"), ("heads h", "n_heads"), ("head dim", "head_dim"),
            ("FFN h_ff", "hidden_dim"), ("context", "max_seq_len"), ("vocab V", "vocab_size")]
    y0, dy = 0.83, 0.052
    xs = [0.0, 0.48, 0.66, 0.84]
    for xi, cl in zip(xs, cols):
        r.text(xi, y0, cl, fontsize=9.5, weight="bold", color=COLOR.get(f"tinystories-{cl.lower()}", INK))
    r.plot([0, 0.98], [y0 - 0.018, y0 - 0.018], color=GRID, lw=1)
    extra = [("parameters", lambda m: f"{summ[m]['config']['n_params'] / 1e6:.2f}M"),
             (".bin (fp32)", lambda m: f"{summ[m]['llama2c_bin_bytes'] / 2**20:.1f} MiB"),
             ("held-out PPL", lambda m: f"{summ[m]['heldout_ppl_after']:.2f}"),
             ("train time (T4)", lambda m: f"{summ[m]['train']['seconds'] / 60:.0f} min"),
             ("tokens seen", lambda m: f"{summ[m]['train']['tokens_seen'] / 1e6:.0f}M")]
    allrows = [(lab, (lambda key: lambda m: f"{summ[m]['config'][key]:,}")(key)) for lab, key in rows] + extra
    for i, (lab, fn) in enumerate(allrows):
        y = y0 - (i + 1) * dy
        r.text(xs[0], y, lab, fontsize=8.8, color=INK2)
        for xi, m in zip(xs[1:], MODELS):
            r.text(xi, y, fn(m), fontsize=8.8)
        if i == len(rows) - 1:
            r.plot([0, 0.98], [y - 0.02, y - 0.02], color=GRID, lw=1)
    y = y0 - (len(allrows) + 1.3) * dy
    r.text(0, y, "Export: llama2.c .bin (v0)", fontsize=10, weight="bold")
    r.text(0, y - 0.03, "header 7×int32: d, h_ff, N, h, n_kv, V, seq\n"
                        "then fp32: emb | att-norm | Wq | Wk | Wv | Wo |\n"
                        "ffn-norm | W1 | W2 | W3 | final-norm | RoPE cos/sin\n"
                        "checked: NumPy run.c port = TF logits (≤ 1.3e-5)",
           fontsize=8.2, color=INK2, va="top", family="DejaVu Sans Mono")
    save(fig, "fig0_model_architecture")


# --------------------------------------------------------------------- 8. k-means clustering vs uniform
def fig_clustering():
    p = RES / "clustering" / "summary.json"
    if not p.exists():
        return
    summ_c = json.loads(p.read_text())
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.9), gridspec_kw={"wspace": 0.32})
    style = {"int8": ("INT8 g32", SERIES[0], "o"), "int4h": ("INT4 g32, fp16 scales", SERIES[0], "s"),
             "int3h": ("INT3 g32, fp16 scales", SERIES[0], "^"),
             "k16x": ("k-means 16", SERIES[1], "s"), "k8x": ("k-means 8", SERIES[1], "^")}
    for ax, m in zip(axes, MODELS):
        res = summ_c[m]["methods"]
        ax.axhline(res["fp32"]["ppl"], color=INK2, lw=1, ls=(0, (4, 3)), label="FP32")
        for key, (lab, col, mk) in style.items():
            r = dict(res[key], ppl=float(np.exp(res[key]["heldout_loss"])))  # same rounding as the rest of Step 0
            lo, hi = summ_c[m]["bootstrap"]["per_method"][key]["ci95"]
            ax.errorbar(r["MiB"], r["ppl"], yerr=[[r["ppl"] - lo], [hi - r["ppl"]]], fmt="none", ecolor=col,
                        elinewidth=1, capsize=0, zorder=3)
            ax.scatter(r["MiB"], r["ppl"], s=55, color=col, marker=mk, edgecolor=SURFACE, linewidth=1.2,
                       label=lab, zorder=4)
            left = key.startswith("k")  # k-means labels to the left, uniform labels to the right
            ax.annotate(f"{r['ppl']:.2f}", (r["MiB"], r["ppl"]), xytext=(-7 if left else 7, 3),
                        textcoords="offset points", fontsize=7.5, color=INK2, ha="right" if left else "left")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.minorticks_off()
        xs = []
        for v in sorted(res[k]["MiB"] for k in style):  # one tick for sizes within 3 % of each other
            if not xs or v > xs[-1] * 1.03:
                xs.append(v)
        ax.set_xticks(xs, [f"{v:.2f}" for v in xs], fontsize=7.5, rotation=45, ha="right")
        ax.set_xlim(min(xs) / 1.25, max(xs) * 1.25)
        ys = [res[k]["ppl"] for k in style] + [res["fp32"]["ppl"]]
        ax.set_yticks([round(v, 1) for v in sorted(ys)[::2]], [f"{v:.1f}" for v in sorted(ys)[::2]])
        ax.set_title(f"{LABEL[m]} model", loc="left")
        ax.set_xlabel("weights file [MiB, log]")
    axes[0].set_ylabel("held-out perplexity [log]")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, fontsize=8, bbox_to_anchor=(0.5, -0.1))
    fig.text(0.5, -0.15, "95 % bootstrap CIs are drawn as vertical bars; most are narrower than the markers "
             "(widths in results/clustering/summary.json).", ha="center", fontsize=7.5, color=INK2)
    fig.suptitle("k-means clustering (one codebook per matrix, converged) vs uniform group-32 quantization; "
                 "95 % bootstrap CIs, no fine-tuning",
                 x=0.07, ha="left", fontsize=10.5, fontweight="bold", y=1.04)
    save(fig, "fig7_clustering_vs_uniform")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig_architecture()
    fig_training()
    fig_quality_size()
    fig_params()
    fig_lut()
    fig_budget()
    fig_calib()
    fig_clustering()
