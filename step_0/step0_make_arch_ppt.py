"""Build the architecture-focused Step 0 deck (results/Step0_Model_Architecture.pptx).

Everything is computed from the model configs and the files in results/; diagrams are native
PowerPoint shapes and charts (editable). Helpers live in ppt_common.py.

    python step0_make_arch_ppt.py
"""
import ppt_common as pc
from ppt_common import *  # noqa: F401,F403
from ppt_common import RES, prs, summ

pc.FOOTER = "Model 0 · Architecture"
OUT = RES / "Step0_Model_Architecture.pptx"
prs.core_properties.title = "Model 0 - Architecture of the Step 0 base decoders"

CFG = {m: summ[m]["config"] for m in MODELS}


def P(m):
    """Parameter groups of one model, from its config."""
    c = CFG[m]
    d, L, h, V = c["dim"], c["n_layers"], c["hidden_dim"], c["vocab_size"]
    return dict(d=d, L=L, H=c["n_heads"], hd=c["head_dim"], h=h, V=V, T=c["max_seq_len"],
                emb=V * d, attn_l=4 * d * d, mlp_l=3 * d * h, norm_l=2 * d,
                attn=L * 4 * d * d, mlp=L * 3 * d * h, norms=(2 * L + 1) * d, total=c["n_params"])


def arrow(slide, x, y, w=0.32, h=0.26, down=False, color="9AA3B5", name="Arrow"):
    a = slide.shapes.add_shape(MSO_SHAPE.DOWN_ARROW if down else MSO_SHAPE.RIGHT_ARROW,
                               Inches(x), Inches(y), Inches(w), Inches(h))
    a.fill.solid()
    a.fill.fore_color.rgb = rgb(color)
    a.line.fill.background()
    a.shadow.inherit = False
    a.name = name
    return a


def node(slide, x, y, w, h, title, shape_txt, fill, name, title_color=INK, sub_color=MUTED, size=14):
    b = box(slide, x, y, w, h, fill=fill, name=name)
    tf = b.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.08)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = title
    r.font.size, r.font.bold, r.font.name = Pt(size), True, BODY
    r.font.color.rgb = rgb(title_color)
    if shape_txt:
        p2 = tf.add_paragraph()
        p2.alignment = PP_ALIGN.CENTER
        r2 = p2.add_run()
        r2.text = shape_txt
        r2.font.size, r2.font.name = Pt(12), BODY
        r2.font.color.rgb = rgb(sub_color)
    return b


def dot(slide, x, y, c, size=0.42, name="Icon"):
    d = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(size), Inches(size))
    d.fill.solid()
    d.fill.fore_color.rgb = rgb(c)
    d.line.fill.background()
    d.shadow.inherit = False
    d.name = name
    return d


ATT, MLPC, NRM, EMB = "DCE8F8", "FCE3D7", "ECEDEF", "D7F1E6"
m8 = P("tinystories-8m")

# ------------------------------------------------------------------ 1. title
s = new_slide(dark=True, notes=(
    "This deck is about the architecture of Model 0, the uncompressed base decoder that every later compression "
    "step starts from. Three sizes share one design; all numbers come from the configs and step_0/results."))
text(s, 0.9, 1.2, 11.6, 1.9, "Model 0: Architecture of the Base Decoders", size=46, color=WHITE, font=HEAD,
     bold=True)
text(s, 0.9, 3.35, 11.0, 1.2, "Llama-style decoder-only small language models at 1M, 3M and 8M parameters, "
     "built in TensorFlow and exported to the llama2.c format", size=20, color="CFD6E6")
for i, c in enumerate(SERIES[:3]):
    dot(s, 0.9 + i * 0.42, 4.85, c, size=0.26, name=f"Model dot {i + 1}")
text(s, 0.9, 5.45, 11, 0.4, "Sudhansu Biswal  ·  NIT Delhi  ·  Step 0 of the compression pipeline", size=16,
     color="9AA3B5")

# ------------------------------------------------------------------ 2. whole model
s = new_slide("The whole model on one page", notes=(
    "Token ids go through the embedding, then N identical transformer layers, a final RMSNorm and the classifier. "
    "The classifier reuses the embedding matrix. Each layer has an attention half and an MLP half, each wrapped in "
    "a pre-norm residual connection."))
pic = s.shapes.add_picture(str(RES / "figures" / "fig0_model_architecture.png"), Inches(0.6), Inches(1.35),
                           height=Inches(5.55))
pic.name = "Model 0 architecture diagram"
x0 = 0.6 + pic.width / 914400 + 0.35
bullets(s, x0, 1.55, 13.333 - x0 - 0.6, 5.2, [
    [("Input: ", {"bold": True}), ("up to 256 token ids, BOS = 1", {})],
    [("N layers: ", {"bold": True}), ("attention half + MLP half, each pre-norm with a residual", {})],
    [("Output: ", {"bold": True}), ("final RMSNorm, then the tied classifier gives 2,048 logits", {})],
    [("Sizes: ", {"bold": True}), ("only d, N and h change between 1M, 3M and 8M", {})],
], size=15, name="Overview notes")

# ------------------------------------------------------------------ 3. design choices
s = new_slide("Six design choices", notes=(
    "All six follow the llama2.c reference so the exported file runs in run.c unchanged. Tying the classifier to "
    "the embedding saves V times d parameters, which matters most for the 1M model. Keeping the head dimension at 32 "
    "in every size gives the same kernel shapes for SIMD code on the edge device."))
choices = [
    ("RMSNorm", "Scales by the root-mean-square only (ε = 1e-5); no mean, no bias.", SERIES[0]),
    ("RoPE", "Rotates q and k pairs by position (θ = 10⁴); no position table, 0 parameters.", SERIES[1]),
    ("SwiGLU MLP", "Gated feed-forward: W2(SiLU(W1·x) ⊙ W3·x), width h_ff ≈ 8d/3.", SERIES[2]),
    ("Tied classifier", "Output layer = embedding matrixᵀ; saves V·d parameters (25 % of 1M).", SERIES[3]),
    ("No biases", "Only weight matrices and norm scales; fewer tensors to compress.", SERIES[0]),
    ("Head dim 32", "Every size uses 32-wide heads: identical kernel shapes for edge SIMD.", SERIES[1]),
]
cw, ch_, gx, gy = 3.85, 2.0, 0.27, 0.35
for i, (h, b, c) in enumerate(choices):
    x = 0.6 + (i % 3) * (cw + gx)
    y = 1.75 + (i // 3) * (ch_ + gy)
    box(s, x, y, cw, ch_, name=f"Choice card {i + 1}")
    dot(s, x + 0.3, y + 0.3, c, name=f"Choice icon {i + 1}")
    text(s, x + 0.9, y + 0.28, cw - 1.1, 0.5, h, size=20, color=NAVY, font=HEAD, bold=True,
         anchor=MSO_ANCHOR.MIDDLE)
    text(s, x + 0.3, y + 0.95, cw - 0.6, 1.4, b, size=15, color=INK)

# ------------------------------------------------------------------ 4. one recipe, three sizes
s = new_slide("One recipe, three sizes", notes=(
    "Only the width d, the number of layers N and the number of heads change. The FFN width follows the llama2.c "
    "rule: two thirds of 4d, rounded up to a multiple of 32. The parameter count formula reproduces the stored "
    "counts exactly."))
rows = [("", "1M", "3M", "8M")]
for lab, key in (("width d", "d"), ("layers N", "L"), ("heads h", "H"), ("head dim", "hd"), ("FFN width h_ff", "h"),
                 ("context", "T"), ("vocabulary V", "V")):
    rows.append((lab, *[f"{P(m)[key]:,}" for m in MODELS]))
rows.append(("parameters", *[f"{P(m)['total']:,}" for m in MODELS]))
tbl = s.shapes.add_table(len(rows), 4, Inches(0.6), Inches(1.5), Inches(6.4), Inches(5.0)).table
s.shapes[-1].name = "Configuration table"
tbl.columns[0].width = Inches(2.35)
for j in range(1, 4):
    tbl.columns[j].width = Inches(1.35)
for i, row in enumerate(rows):
    for j, v in enumerate(row):
        cell = tbl.cell(i, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = rgb(NAVY if i == 0 else (TINT if i % 2 else WHITE))
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = v or " "
        r.font.size, r.font.name = Pt(15), BODY
        r.font.bold = i == 0 or j == 0 or i == len(rows) - 1
        r.font.color.rgb = rgb(WHITE if i == 0 else (SERIES[j - 1] if (i == 0 and j) else INK))
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
box(s, 7.45, 1.5, 5.25, 5.0, name="Formula card")
text(s, 7.8, 1.75, 4.6, 0.5, "Sizing rules", size=22, color=NAVY, font=HEAD, bold=True)
text(s, 7.8, 2.45, 4.6, 0.35, "FFN width", size=15, color=INK, bold=True)
text(s, 7.8, 2.85, 4.6, 0.5, "h_ff = 32 · ⌈ (8d/3) / 32 ⌉", size=18, color=NAVY, font="Cambria Math")
text(s, 7.8, 3.6, 4.6, 0.35, "Parameters", size=15, color=INK, bold=True)
text(s, 7.8, 4.0, 4.6, 0.9, "V·d + N·(4d² + 3·d·h_ff + 2d) + d", size=18, color=NAVY, font="Cambria Math")
text(s, 7.8, 4.85, 4.6, 1.5, ["embedding (tied) + N × (attention + MLP + 2 norms) + final norm",
                              "Matches the stored counts exactly: 1,066,112 / 3,049,920 / 7,754,496."],
     size=13, color=MUTED, spacing=6)

# ------------------------------------------------------------------ 5. one layer, tensor shapes
s = new_slide("Inside one layer: tensor shapes (8M)", notes=(
    "Shapes for the 8M model on a training window of T tokens (T up to 256): d = 256, 8 heads of 32, h_ff = 704. "
    "Top row is the attention half, bottom row the MLP half. Both start with RMSNorm and end with a residual add. "
    "The score tensor is the only one that grows with T squared."))
text(s, 0.6, 1.4, 4, 0.4, "Attention half", size=17, color=NAVY, font=HEAD, bold=True)
text(s, 0.6, 4.25, 4, 0.4, "MLP half", size=17, color=NAVY, font=HEAD, bold=True)
row1 = [("RMSNorm", "x  [T, 256]", NRM), ("Wq · Wk · Wv", "3 × [256 → 256]", ATT), ("RoPE on q, k", "[T, 8, 32]", ATT),
        ("scores", "qkᵀ/√32 [8, T, T]", ATT), ("softmax · v", "[T, 8, 32]", ATT), ("Wo + residual", "[T, 256]", ATT)]
row2 = [("RMSNorm", "h  [T, 256]", NRM), ("W1 · W3", "2 × [256 → 704]", MLPC), ("SiLU(a) ⊙ b", "[T, 704]", MLPC),
        ("W2", "[704 → 256]", MLPC), ("+ residual", "[T, 256]", MLPC)]
bw, step = 1.72, 2.07
for k, (t, sh, f) in enumerate(row1):
    node(s, 0.6 + k * step, 1.95, bw, 1.35, t, sh, f, name=f"Attention step {k + 1}")
    if k < len(row1) - 1:
        arrow(s, 0.6 + k * step + bw + 0.02, 2.5, w=0.3, name=f"Attention arrow {k + 1}")
for k, (t, sh, f) in enumerate(row2):
    node(s, 0.6 + k * step, 4.75, bw, 1.35, t, sh, f, name=f"MLP step {k + 1}")
    if k < len(row2) - 1:
        arrow(s, 0.6 + k * step + bw + 0.02, 5.3, w=0.3, name=f"MLP arrow {k + 1}")
arrow(s, 0.6 + bw / 2 - 0.16, 3.45, w=0.32, h=0.6, down=True, name="To MLP arrow")
text(s, 0.6 + bw / 2 + 0.3, 3.55, 6.0, 0.45, "h = output of the attention half feeds the MLP half", size=12,
     color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
node(s, 0.6 + 5 * step, 4.75, bw, 1.35, "next layer", "× 9 layers in 8M", "FFFFFF", name="Next layer",
     title_color=NAVY)
arrow(s, 0.6 + 4 * step + bw + 0.02, 5.3, w=0.3, name="MLP arrow 5")
text(s, 0.6, 6.35, 12.1, 0.4, "Causal mask: position t only attends to positions ≤ t. Heads: 4 / 6 / 8 in the "
     "1M / 3M / 8M models, always 32 wide.", size=13, color=MUTED)

# ------------------------------------------------------------------ 6. attention block
s = new_slide("Attention block: multi-head with RoPE", notes=(
    "Every head has its own 32-dimensional slice of q, k and v. RoPE rotates consecutive pairs of q and k by an "
    "angle that grows with position, so attention scores depend on relative distance. There is no grouped-query "
    "sharing: n_kv_heads equals n_heads. The block has 4 d squared parameters per layer."))
box(s, 0.6, 1.5, 7.0, 5.0, name="Attention formula card")
text(s, 0.95, 1.75, 6.4, 0.45, "Per layer, per position t", size=20, color=NAVY, font=HEAD, bold=True)
steps_att = [("1", "Project", "q, k, v = Wq·x̂, Wk·x̂, Wv·x̂   (x̂ = RMSNorm(x))"),
             ("2", "Rotate", "(x₂ⱼ, x₂ⱼ₊₁) ↦ rotation by t·θⱼ,  θⱼ = 10000^(−2j/32)"),
             ("3", "Score", "sₜᵤ = qₜ·kᵤ / √32  for u ≤ t  (causal)"),
             ("4", "Mix", "oₜ = Σᵤ softmax(sₜ)ᵤ · vᵤ,  per head"),
             ("5", "Output", "x ← x + Wo·concat(heads)")]
for i, (n, h, f) in enumerate(steps_att):
    y = 2.4 + i * 0.8
    dot(s, 0.95, y + 0.02, SERIES[0], size=0.4, name=f"Attention step icon {n}")
    text(s, 0.95, y + 0.02, 0.4, 0.4, n, size=14, color=WHITE, bold=True, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE)
    text(s, 1.55, y, 1.2, 0.45, h, size=15, color=INK, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 2.75, y, 4.75, 0.45, f, size=14, color=INK, anchor=MSO_ANCHOR.MIDDLE, font="Cambria Math")
stat(s, 8.1, 1.55, 4.6, "4·d²", "parameters per layer",
     " / ".join(f"{P(m)['attn_l']:,}" for m in MODELS) + "  (1M / 3M / 8M)", color=SERIES[0])
stat(s, 8.1, 3.35, 4.6, "4 · 6 · 8", "heads of 32 each", "n_kv_heads = n_heads (no grouped-query sharing)",
     color=SERIES[0])
stat(s, 8.1, 5.15, 4.6, "0", "position parameters", "RoPE is computed, not learned", color=SERIES[0])

# ------------------------------------------------------------------ 7. MLP block
s = new_slide("SwiGLU MLP: most of the parameters", notes=(
    "The MLP has three matrices: W1 and W3 expand from d to h_ff, the SiLU of the first gates the second, and W2 "
    "projects back. With h_ff about 8d/3 this costs 3 d h_ff, about 8 d squared, twice the attention block. "
    "That is why the MLP holds 51 to 63 percent of each model."))
cd = CategoryChartData()
cd.categories = [SHORT[m] for m in MODELS]
cd.add_series("attention (4d²)", [P(m)["attn_l"] / 1e3 for m in MODELS])
cd.add_series("MLP (3·d·h_ff)", [P(m)["mlp_l"] / 1e3 for m in MODELS])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.4), Inches(7.2), Inches(5.0), cd)
gf.name = "Per-layer parameter chart"
ch = gf.chart
style_chart(ch)
color_series(ch, [SERIES[1], SERIES[2]], gap=70, overlap=-8)
labels(ch.plots[0], fmt="#,##0", size=12)
axis_title(ch.value_axis, "parameters per layer [thousands]")
ch.value_axis.tick_labels.number_format = "#,##0"
ch.value_axis.tick_labels.number_format_is_linked = False
text(s, 0.6, 6.45, 7.2, 0.4, "Per-layer weights of one transformer layer", size=12, color=MUTED)
box(s, 8.25, 1.5, 4.45, 5.0, name="MLP formula card")
text(s, 8.6, 1.75, 3.9, 0.5, "y = W2 · ( SiLU(W1·x̂) ⊙ W3·x̂ )", size=17, color=NAVY, font="Cambria Math")
text(s, 8.6, 2.45, 3.9, 0.4, "SiLU(a) = a · σ(a)", size=15, color=MUTED, font="Cambria Math")
stat(s, 8.6, 3.05, 3.9, "352 · 512 · 704", "FFN width h_ff", "≈ 8d/3, rounded up to 32", color=SERIES[2],
     big_size=30)
stat(s, 8.6, 4.75, 3.9, "51 · 58 · 63 %", "of all parameters", "1M / 3M / 8M", color=SERIES[2], big_size=30)

# ------------------------------------------------------------------ 8. where the parameters live
s = new_slide("Where the parameters live", notes=(
    "As the model grows, the embedding share falls from 25 to 7 percent because it only grows with d, while the "
    "layers grow with d squared times N. The MLP share rises to 63 percent. RMSNorm scales are below 0.1 percent."))
cd = CategoryChartData()
cd.categories = [SHORT[m] for m in MODELS]
for lab, key in (("embedding (tied)", "emb"), ("attention", "attn"), ("MLP (SwiGLU)", "mlp")):
    cd.add_series(lab, [P(m)[key] / 1e6 for m in MODELS])
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_STACKED_100, Inches(0.6), Inches(1.4), Inches(8.0), Inches(4.9), cd)
gf.name = "Parameter share chart"
ch = gf.chart
style_chart(ch)
color_series(ch, SERIES[:3], gap=55, overlap=100)
ch.category_axis.reverse_order = True
ch.category_axis.crosses = XL_AXIS_CROSSES.MAXIMUM
ch.value_axis.tick_labels.number_format = "0%"
ch.value_axis.tick_labels.number_format_is_linked = False
for ser in ch.plots[0].series:
    labels(ser, fmt="0.00", size=12, pos=XL_LABEL_POSITION.CENTER)
    ser.data_labels.font.color.rgb = rgb(WHITE)
text(s, 0.6, 6.35, 8.0, 0.4, "Share of parameters; labels in millions", size=12, color=MUTED)
for i, m in enumerate(MODELS):
    p = P(m)
    y = 1.55 + i * 1.65
    text(s, 9.1, y, 3.6, 0.65, f"{p['total'] / 1e6:.2f}M", size=34, color=SERIES[i], font=HEAD, bold=True)
    text(s, 9.1, y + 0.7, 3.6, 0.7, f"{SHORT[m]}: embedding {100 * p['emb'] / p['total']:.0f} %, "
         f"MLP {100 * p['mlp'] / p['total']:.0f} %", size=14, color=MUTED)

# ------------------------------------------------------------------ 9. decode view
s = new_slide("Generating text: one token at a time", notes=(
    "At inference the model runs one token per step and reuses earlier keys and values from a KV cache. Each step "
    "reads every weight once, about 2 floating-point operations per weight. The cache grows by 2 times N times d "
    "values per token: 4, 9 and 18 KiB in FP32. The measured dense FP32 latency per token comes from the Step 0 "
    "kernel LUT on x86 CPUs, not on the edge device."))
meta = {d: json.loads((RES / "latency_lut" / f"lut_{d}_meta.json").read_text()) for d in ("kaggle_cpu", "local_pc")}
cd = CategoryChartData()
cd.categories = [SHORT[m] for m in MODELS]
cd.add_series("Kaggle CPU", [meta["kaggle_cpu"]["dense_fp32_ms_per_token"][m] for m in MODELS])
cd.add_series("Local PC", [meta["local_pc"]["dense_fp32_ms_per_token"][m] for m in MODELS])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.4), Inches(5.6), Inches(4.9), cd)
gf.name = "Latency per token chart"
ch = gf.chart
style_chart(ch)
color_series(ch, SERIES[:2], gap=70, overlap=-8)
labels(ch.plots[0], fmt="0.00", size=12)
axis_title(ch.value_axis, "ms per token, dense FP32 (LUT sum)")
text(s, 0.6, 6.4, 5.6, 0.4, "Single-threaded C kernels on x86, context 128", size=12, color=MUTED)
rows = [("per generated token", "1M", "3M", "8M")]
rows.append(("weights read (FP32)", *[f"{summ[m]['llama2c_bin_bytes'] / 2**20:.1f} MiB" for m in MODELS]))
rows.append(("compute ≈ 2·params", *[f"{2 * P(m)['total'] / 1e6:.1f} MFLOP" for m in MODELS]))
rows.append(("KV cache added", *[f"{2 * P(m)['L'] * P(m)['d'] * 4 / 1024:.0f} KiB" for m in MODELS]))
rows.append(("KV cache at 256 tokens", *[f"{2 * P(m)['L'] * P(m)['d'] * 4 * 256 / 2**20:.2f} MiB" for m in MODELS]))
tbl = s.shapes.add_table(len(rows), 4, Inches(6.6), Inches(1.5), Inches(6.1), Inches(3.4)).table
s.shapes[-1].name = "Decode cost table"
tbl.columns[0].width = Inches(2.35)
for j in range(1, 4):
    tbl.columns[j].width = Inches(1.25)
for i, row in enumerate(rows):
    for j, v in enumerate(row):
        cell = tbl.cell(i, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = rgb(NAVY if i == 0 else (TINT if i % 2 else WHITE))
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = v
        r.font.size, r.font.name = Pt(14), BODY
        r.font.bold = i == 0 or j == 0
        r.font.color.rgb = rgb(WHITE if i == 0 else INK)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
text(s, 6.6, 5.2, 6.1, 1.2, "Every token reads all weights once, so weight bits set the memory traffic. The KV "
     "cache grows with context, so its size sets the RAM limit on small devices.", size=14, color=INK)

# ------------------------------------------------------------------ 10. the .bin file
s = new_slide("Exported file: llama2.c .bin layout", notes=(
    "The exported file is a 28-byte header of seven int32 values followed by float32 tensors in the order run.c "
    "reads them. The MLP matrices are 63 percent of the 8M file. The RoPE tables are written for compatibility "
    "with run.c, which skips them."))
sec = []
for m in MODELS:
    p = P(m)
    sec.append(dict(header=28, emb=p["emb"] * 4, attn=p["attn"] * 4, mlp=p["mlp"] * 4, norms=p["norms"] * 4,
                    rope=p["T"] * p["hd"] * 4))
for m, b in zip(MODELS, sec):
    assert sum(b.values()) == summ[m]["llama2c_bin_bytes"], m
cd = CategoryChartData()
cd.categories = [SHORT[m] for m in MODELS]
for lab, key in (("embedding", "emb"), ("attention", "attn"), ("MLP", "mlp")):
    cd.add_series(lab, [b[key] / 2**20 for b in sec])
cd.add_series("norms + RoPE + header", [(b["norms"] + b["rope"] + b["header"]) / 2**20 for b in sec])
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_STACKED, Inches(0.6), Inches(1.4), Inches(6.6), Inches(4.9), cd)
gf.name = "File size chart"
ch = gf.chart
style_chart(ch)
color_series(ch, [SERIES[0], SERIES[1], SERIES[2], "9AA3B5"], gap=55, overlap=100)
ch.category_axis.reverse_order = True
ch.category_axis.crosses = XL_AXIS_CROSSES.MAXIMUM
ch.value_axis.minimum_scale, ch.value_axis.maximum_scale, ch.value_axis.major_unit = 0, 30, 5
axis_title(ch.value_axis, "file size [MiB]")
for ser in list(ch.plots[0].series)[:3]:
    labels(ser, fmt="0.0", size=12, pos=XL_LABEL_POSITION.CENTER)
    ser.data_labels.font.color.rgb = rgb(WHITE)
    for i, v in enumerate(ser.values):
        if v < 1.2:
            ser.points[i].data_label.has_text_frame = True
            ser.points[i].data_label.text_frame.text = ""
text(s, 0.6, 6.4, 6.6, 0.4, "Totals: 4.1 / 11.7 / 29.6 MiB (FP32); sections sum exactly to the file size",
     size=12, color=MUTED)
layout = [("header", "7 × int32: d, h_ff, N, h, n_kv, V, seq", "9AA3B5"),
          ("embedding", "V × d", SERIES[0]),
          ("attention", "norm · Wq · Wk · Wv · Wo  (all layers)", SERIES[1]),
          ("MLP", "norm · W1 · W2 · W3  (all layers)", SERIES[2]),
          ("tail", "final norm · RoPE cos / sin tables", "9AA3B5")]
text(s, 7.7, 1.5, 5.0, 0.45, "Byte order in the file", size=20, color=NAVY, font=HEAD, bold=True)
for i, (h, d_, c) in enumerate(layout):
    y = 2.15 + i * 0.85
    b = box(s, 7.7, y, 5.0, 0.7, fill=TINT, name=f"Layout row {i + 1}")
    dot(s, 7.9, y + 0.17, c, size=0.36, name=f"Layout icon {i + 1}")
    text(s, 8.45, y + 0.05, 1.3, 0.6, h, size=15, color=INK, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 9.75, y + 0.05, 2.85, 0.6, d_, size=12, color=MUTED, anchor=MSO_ANCHOR.MIDDLE)
text(s, 7.7, 6.4, 5.0, 0.4, "Matrices stored [out, in], row-major float32", size=12, color=MUTED)

# ------------------------------------------------------------------ 11-13. k-means weight clustering
import ppt_clustering as pcl  # noqa: E402

pcl.slide_method()
pcl.slide_quality()
pcl.slide_speed()

# ------------------------------------------------------------------ 14. verification
s = new_slide("Proof the export is the same model", notes=(
    "After training, the TensorFlow weights are written to the .bin file, read back, and run by a NumPy port of "
    "run.c: token by token, with its own KV cache and its own RoPE loop. The logits are compared with a float32 "
    "TensorFlow model built from the same file. The tokenizer port is checked the same way."))
flow = [("Keras weights", "trained in TensorFlow", ATT), ("write .bin", "llama2.c v0 layout", EMB),
        ("read .bin", "parse header + tensors", EMB), ("run.c port", "NumPy, token by token, KV cache", MLPC),
        ("compare", "with TF logits (FP32)", NRM)]
fw, fstep = 2.0, 2.52
for k, (t, sh, f) in enumerate(flow):
    node(s, 0.6 + k * fstep, 1.7, fw, 1.4, t, sh, f, name=f"Check step {k + 1}", size=15)
    if k < len(flow) - 1:
        arrow(s, 0.6 + k * fstep + fw + 0.08, 2.27, w=0.36, name=f"Check arrow {k + 1}")
gap = max(summ[m]["export_check"]["max_abs_logit_diff"] for m in MODELS)
checks = [("≤ " + f"{gap:.1e}".replace("e-0", "e-"), "largest logit gap",
           "over 64 validation tokens, all three models"),
          ("100 %", "same top-1 token", "at every position, all three models"),
          ("200 / 200", "tokenizer agreement", "run.c tokenizer port vs SentencePiece")]
for i, (big, lab, sub) in enumerate(checks):
    x = 0.6 + i * 4.1
    box(s, x, 3.75, 3.8, 2.3, name=f"Check card {i + 1}")
    stat(s, x + 0.35, 4.0, 3.2, big, lab, sub, color=SERIES[2], big_size=36)

# ------------------------------------------------------------------ 15. how the sizes perform
s = new_slide("What the three sizes achieve", notes=(
    "Same data, same tokenizer, same recipe: held-out perplexity falls from 6.34 to 4.81 to 4.11 as the model grows "
    "from 1.07M to 7.75M parameters. These are the uncompressed references for the compression steps."))
cd = CategoryChartData()
cd.categories = [f"{SHORT[m]} ({P(m)['total'] / 1e6:.2f}M)" for m in MODELS]
cd.add_series("held-out perplexity", [round(float(np.exp(summ[m]["heldout_loss_after"])), 2) for m in MODELS])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.4), Inches(7.0), Inches(5.0), cd)
gf.name = "Perplexity chart"
ch = gf.chart
style_chart(ch, legend=False, size=13)
ch.plots[0].vary_by_categories = True
for i, pt in enumerate(ch.plots[0].series[0].points):
    pt.format.fill.solid()
    pt.format.fill.fore_color.rgb = rgb(SERIES[i])
ch.plots[0].gap_width = 70
labels(ch.plots[0], fmt="0.00", size=14)
ch.value_axis.minimum_scale, ch.value_axis.maximum_scale = 0, 7
axis_title(ch.value_axis, "held-out perplexity (lower is better)")
for i, m in enumerate(MODELS):
    y = 1.55 + i * 1.65
    t = summ[m]["train"]
    text(s, 8.1, y, 4.6, 0.6, f"{SHORT[m]} · {t['seconds'] / 60:.0f} min on one T4", size=20, color=SERIES[i],
         font=HEAD, bold=True)
    text(s, 8.1, y + 0.62, 4.6, 0.8, f"{t['steps']:,} steps, {t['tokens_seen'] / 1e6:.0f}M tokens, "
         f"loss {summ[m]['heldout_loss_after']:.3f}", size=14, color=MUTED)

# ------------------------------------------------------------------ 16. summary
s = new_slide("Model 0 in five lines", dark=True, notes=(
    "Model 0 is a small, standard Llama-style decoder chosen so that the same file runs in llama2.c. The MLP holds "
    "most parameters, the KV cache sets the memory limit at long context, and the export matches TensorFlow "
    "numerically. k-means clustering of the weight matrices is a new size option. These are the facts the "
    "compression steps build on."))
lines = [("Standard Llama block", "RMSNorm · RoPE · SwiGLU · tied classifier · no biases · head dim 32", SERIES[0]),
         ("Three sizes, one rule", "d = 128 / 192 / 256, N = 4 / 6 / 9 → 1.07M / 3.05M / 7.75M parameters", SERIES[1]),
         ("Where it is heavy", "MLP holds 51–63 % of weights; KV cache grows 4–18 KiB per token", SERIES[2]),
         ("Portable and verified", "llama2.c .bin matches TensorFlow to ≤ 1.3e-5, same top-1 token", SERIES[3]),
         ("Clustered weights", "k-means 16: 11 % smaller than INT4, +0.11 PPL (8M); not faster",
          SERIES[0])]
for i, (h, b, c) in enumerate(lines):
    y = 1.55 + i * 1.05
    dot(s, 0.75, y + 0.12, c, name=f"Summary icon {i + 1}")
    text(s, 1.45, y, 4.2, 0.6, h, size=22, color=WHITE, font=HEAD, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 5.7, y, 7.0, 0.6, b, size=16, color="CFD6E6", anchor=MSO_ANCHOR.MIDDLE)

prs.save(OUT)
print("wrote", OUT, len(prs.slides), "slides")
