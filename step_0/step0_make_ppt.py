"""Build the Step 0 presentation (results/Step0_Presentation.pptx) from the files in results/.

Native PowerPoint charts (editable) for every graph; the model architecture diagram is the
figure from step0_figures.py. Needs python-pptx only (helpers in ppt_common.py).

    python step0_make_ppt.py
"""
from ppt_common import *  # noqa: F401,F403
from ppt_common import prs, RES

OUT = RES / "Step0_Presentation.pptx"
prs.core_properties.title = "Step 0 - Inputs and setup"

# ------------------------------------------------------------------ 1. title
s = new_slide(dark=True, notes=(
    "Step 0 builds every input the compression pipeline needs: the base models, the calibration data, the device "
    "budgets and a measured latency table. All numbers in this deck come from step_0/results."))
text(s, 0.9, 1.9, 11.5, 1.2, "Step 0: Inputs and Setup", size=48, color=WHITE, font=HEAD, bold=True)
text(s, 0.9, 3.15, 11.0, 1.2, "Base models, calibration data, device budgets and a latency look-up table for "
     "sensitivity-aware joint compression of decoder small language models", size=20, color="CFD6E6")
text(s, 0.9, 5.3, 11, 0.4, "Sudhansu Biswal  ·  NIT Delhi  ·  November 2026", size=16, color="9AA3B5")
for i, c in enumerate(SERIES[:3]):
    sh = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.9 + i * 0.42), Inches(4.65), Inches(0.26), Inches(0.26))
    sh.fill.solid()
    sh.fill.fore_color.rgb = rgb(c)
    sh.line.fill.background()
    sh.shadow.inherit = False
    sh.name = f"Model dot {i + 1}"

# ------------------------------------------------------------------ 2. at a glance
s = new_slide("Step 0 at a glance", notes=(
    "Four inputs. Base models: three Llama-style decoders trained from scratch because no pretrained 1M/3M/8M "
    "llama2.c checkpoints exist. Calibration: 256 stories kept out of training. Budgets: storage F, RAM S, latency T "
    "for a Pi-class and an MCU-class target. LUT: every decode kernel timed once per device."))
cards = [
    ("3", "base models", "1M · 3M · 8M Llama-style decoders, trained in TensorFlow, exported to llama2.c .bin",
     SERIES[0]),
    ("256", "calibration stories", "Held out of pre-training; used only for forward passes in later steps", SERIES[1]),
    ("2", "device budgets", "Pi-class 32 MiB / 64 MiB and MCU-class 6 MiB / 320 KiB (storage F / RAM S)",
     SERIES[2]),
    ("354", "profiled kernels", "Matvec at 32/8/4/3 bits, attention, norms; 1,807 per-layer latency rows", SERIES[3]),
]
cw, gap = 2.8, 0.3
for i, (big, lab, sub, c) in enumerate(cards):
    x = 0.6 + i * (cw + gap)
    box(s, x, 1.75, cw, 4.15, name=f"Card {i + 1}")
    dot = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.35), Inches(2.1), Inches(0.5), Inches(0.5))
    dot.fill.solid()
    dot.fill.fore_color.rgb = rgb(c)
    dot.line.fill.background()
    dot.shadow.inherit = False
    dot.name = f"Card icon {i + 1}"
    text(s, x + 0.35, 2.95, cw - 0.7, 0.9, big, size=54, color=NAVY, font=HEAD, bold=True)
    text(s, x + 0.35, 3.95, cw - 0.7, 0.4, lab, size=18, color=INK, bold=True)
    text(s, x + 0.35, 4.45, cw - 0.7, 1.7, sub, size=14, color=MUTED)

# ------------------------------------------------------------------ 3. model 0 architecture
s = new_slide("Model 0: the Llama-style base decoder", notes=(
    "Model 0 is the uncompressed reference for every later step. Each layer: RMSNorm, Q/K/V projections, RoPE on "
    "q and k, causal multi-head attention with head dimension 32, output projection and residual; then RMSNorm, "
    "SwiGLU MLP and a second residual. The classifier shares the embedding weights. Exported to the llama2.c v0 "
    "format and checked against a NumPy port of run.c."))
img = RES / "figures" / "fig0_model_architecture.png"
pic = s.shapes.add_picture(str(img), Inches(0.6), Inches(1.35), height=Inches(5.55))
pic.name = "Model 0 architecture diagram"
x0 = 0.6 + pic.width / 914400 + 0.35
bullets(s, x0, 1.55, 13.333 - x0 - 0.6, 5.2, [
    [("Same recipe, three sizes: ", {"bold": True}), ("width 128 / 192 / 256, 4 / 6 / 9 layers", {})],
    [("Head dim 32 everywhere: ", {"bold": True}), ("SIMD-friendly shapes for edge kernels", {})],
    [("Tied classifier: ", {"bold": True}), ("embedding reused as output layer; no biases", {})],
    [("Export verified: ", {"bold": True}), ("llama2.c .bin matches TF logits to ≤ 1.3e-5", {})],
], size=15, name="Architecture notes")

# ------------------------------------------------------------------ 4. sizes table + param breakdown
s = new_slide("Three sizes from one recipe", notes=(
    "The MLP holds most parameters (51 to 63 percent), the tied embedding shrinks from 25 to 7 percent as the "
    "model grows. Parameter counts are what is stored in the .bin file."))
rows = [("", "1M", "3M", "8M"), ("width d", "128", "192", "256"), ("layers", "4", "6", "9"),
        ("heads × dim", "4 × 32", "6 × 32", "8 × 32"), ("FFN width", "352", "512", "704"),
        ("parameters", *[f"{summ[m]['config']['n_params'] / 1e6:.2f}M" for m in MODELS]),
        (".bin (FP32)", *[f"{summ[m]['llama2c_bin_bytes'] / 2**20:.1f} MiB" for m in MODELS])]
tbl = s.shapes.add_table(len(rows), 4, Inches(0.6), Inches(1.6), Inches(5.6), Inches(4.4)).table
s.shapes[-1].name = "Model size table"
tbl.columns[0].width = Inches(1.9)
for j in range(1, 4):
    tbl.columns[j].width = Inches(1.23)
for i, row in enumerate(rows):
    for j, v in enumerate(row):
        cell = tbl.cell(i, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = rgb(NAVY if i == 0 else (TINT if i % 2 else WHITE))
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = v or " "
        r.font.size = Pt(15)
        r.font.name = BODY
        r.font.bold = i == 0 or j == 0
        r.font.color.rgb = rgb(WHITE if i == 0 else INK)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
cd = CategoryChartData()
cd.categories = [SHORT[m] for m in MODELS]
parts = {"embedding (tied)": [], "attention": [], "MLP (SwiGLU)": []}
for m in MODELS:
    c = summ[m]["config"]
    d, L, h, V = c["dim"], c["n_layers"], c["hidden_dim"], c["vocab_size"]
    parts["embedding (tied)"].append(V * d / 1e6)
    parts["attention"].append(L * 4 * d * d / 1e6)
    parts["MLP (SwiGLU)"].append(L * 3 * d * h / 1e6)
for k, v in parts.items():
    cd.add_series(k, v)
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_STACKED, Inches(6.7), Inches(1.45), Inches(6.0), Inches(4.9), cd)
gf.name = "Parameter breakdown chart"
ch = gf.chart
style_chart(ch)
color_series(ch, SERIES[:3], gap=55, overlap=100)
ch.category_axis.reverse_order = True
ch.category_axis.crosses = XL_AXIS_CROSSES.MAXIMUM  # keep the value axis at the bottom
ch.value_axis.minimum_scale, ch.value_axis.maximum_scale, ch.value_axis.major_unit = 0, 8, 2
axis_title(ch.value_axis, "parameters [millions]")
ch.value_axis.tick_labels.number_format = "0"
ch.value_axis.tick_labels.number_format_is_linked = False
for ser in ch.plots[0].series:
    labels(ser, fmt="0.00", size=11, pos=XL_LABEL_POSITION.CENTER)
    ser.data_labels.font.color.rgb = rgb(WHITE)
    for i, v in enumerate(ser.values):
        if v < 0.45:  # segment too narrow for a label
            ser.points[i].data_label.has_text_frame = True
            ser.points[i].data_label.text_frame.text = ""
text(s, 6.7, 6.4, 6.0, 0.4, "Parameters per block type (millions); RMSNorm weights are < 0.1 %", size=12, color=MUTED)

# ------------------------------------------------------------------ 5. data + calibration
s = new_slide("Data: TinyStories, own tokenizer, held-out calibration", notes=(
    "TinyStories train and validation splits from Hugging Face. A 2,048-token SentencePiece BPE tokenizer with byte "
    "fallback, trained with llama2.c settings; the Python port of the run.c tokenizer reproduces it on 200 of 200 "
    "stories. The 256 calibration stories were removed before tokenizer training and pre-training."))
stat(s, 0.6, 1.55, 4.3, f"{data_sum['train_stories'] / 1e6:.2f}M", "training stories",
     f"{data_sum['train_tokens'] / 1e6:.0f}M tokens; {data_sum['val_stories']:,} validation stories")
stat(s, 0.6, 3.35, 4.3, "2,048", "token BPE vocabulary", "run.c tokenizer port = SentencePiece on 200 / 200 stories")
stat(s, 0.6, 5.15, 4.3, "256", "calibration stories",
     f"never trained on; mean {data_sum['calibration_tokens_mean']:.0f} tokens, {data_sum['calibration_truncated']} cut at 256")
L_ = np.load(RES / "data" / "calibration.npz")["lengths"]
edges = np.arange(96, 272, 16)
hist, _ = np.histogram(L_, bins=edges)
cd = CategoryChartData()
cd.categories = [f"{a}–{b - 1}" if b < 256 else "240–256" for a, b in zip(edges[:-1], edges[1:])]
cd.add_series("stories", hist.tolist())
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(5.4), Inches(1.45), Inches(7.3), Inches(5.0), cd)
gf.name = "Calibration length histogram"
ch = gf.chart
style_chart(ch, legend=False)
color_series(ch, [SERIES[0]], gap=12)
labels(ch.plots[0], fmt="0", size=11)
axis_title(ch.category_axis, "tokens per calibration story (BOS included)")
axis_title(ch.value_axis, "stories")
text(s, 5.4, 6.5, 7.3, 0.4, "Calibration set: token-length distribution", size=12, color=MUTED)

# ------------------------------------------------------------------ 6. training pipeline on Kaggle
s = new_slide("Training on Kaggle: one model per GPU", notes=(
    "The notebook 'step 0' ran on Kaggle with two T4 GPUs. The first version used MirroredStrategy, which fails "
    "with Keras' loss-scale optimizer, so each GPU runs its own process: GPU 0 trains the 8M model, GPU 1 trains "
    "1M and then 3M. Total run about 2 h 20 min."))
lanes = [("CPU", [("Prepare data", "5 min", SERIES[3], 0.6, 2.3)]),
         ("GPU 1", [("Train 1M", "15 min", SERIES[0], 3.25, 1.65), ("Train 3M", "46 min", SERIES[1], 5.1, 2.6)]),
         ("GPU 0", [("Train 8M", "2 h 6 min", SERIES[2], 3.25, 6.0)]),
         ("CPU", [("Export + verify, LUT, budget check", "≈ 5 min", "7C8597", 9.55, 3.15)])]
ys = [1.7, 2.75, 3.8, 1.7]
for (lane, steps), y in zip(lanes, ys):
    for lab, dur, c, x, w in steps:
        b = box(s, x, y, w, 0.85, fill=c, name=f"Flow {lab}")
        tf = b.text_frame
        tf.margin_left = Inches(0.15)
        tf.word_wrap = True
        tf.paragraphs[0].alignment = PP_ALIGN.LEFT
        r = tf.paragraphs[0].add_run()
        r.text = lab
        r.font.size, r.font.bold, r.font.name = Pt(15), True, BODY
        r.font.color.rgb = rgb(WHITE)
        p2 = tf.add_paragraph()
        r2 = p2.add_run()
        r2.text = dur
        r2.font.size, r2.font.name = Pt(13), BODY
        r2.font.color.rgb = rgb(WHITE)
for lane, y in (("GPU 1", 2.75), ("GPU 0", 3.8)):
    text(s, 1.55, y + 0.25, 1.5, 0.4, lane, size=14, color=MUTED, bold=True, align=PP_ALIGN.RIGHT)
box(s, 0.6, 4.95, 12.1, 1.5, fill=TINT, name="Recipe card")
text(s, 0.9, 5.1, 3.0, 0.4, "Recipe", size=18, color=NAVY, font=HEAD, bold=True)
text(s, 0.9, 5.55, 5.6, 1.1, ["AdamW (β 0.9 / 0.95), weight decay 0.1, clip 1.0",
                              "warmup 1k steps, cosine to 10 % of peak LR"], size=14, color=INK, spacing=4)
text(s, 6.8, 5.55, 5.7, 1.1, ["batch 128 × 256 tokens, fp16 + XLA",
                              "peak LR 1e-3 / 8e-4 / 6e-4; 10k / 15k / 20k steps"], size=14, color=INK, spacing=4)

# ------------------------------------------------------------------ 7. training curves
s = new_slide("Loss drops fast, then keeps improving", notes=(
    "Validation loss on 6,400 fixed windows of 256 tokens, measured every 1,000 steps; before training it was 7.61 "
    "to 7.64 for all three models (off the scale). "
    "Training loss is the mean over each 1,000-step epoch. Train and validation stay close: no overfitting."))
cd = XyChartData()
for m in MODELS:
    log = read_csv(RES / "models" / m / "train_log.csv")
    ser = cd.add_series(f"{SHORT[m]} validation")
    for r in log:
        ser.add_data_point((int(r["epoch"]) + 1) * 1000, float(r["val_loss"]))
for m in MODELS:
    log = read_csv(RES / "models" / m / "train_log.csv")
    ser = cd.add_series(f"{SHORT[m]} training")
    for r in log[1:]:
        ser.add_data_point((int(r["epoch"]) + 1) * 1000, float(r["loss"]))
gf = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES, Inches(0.6), Inches(1.4), Inches(8.6), Inches(4.95), cd)
gf.name = "Training curves chart"
ch = gf.chart
style_chart(ch)
ch.legend.position = XL_LEGEND_POSITION.RIGHT
for i, ser in enumerate(ch.plots[0].series):
    c = SERIES[i % 3]
    ser.format.line.color.rgb = rgb(c)
    ser.format.line.width = Pt(2.25 if i < 3 else 1.5)
    ser.smooth = False
    if i < 3:
        ser.marker.style = XL_MARKER_STYLE.CIRCLE
        ser.marker.size = 6
        ser.marker.format.fill.solid()
        ser.marker.format.fill.fore_color.rgb = rgb(c)
        ser.marker.format.line.color.rgb = rgb(WHITE)
    else:
        ser.format.line.dash_style = MSO_LINE.DASH
        ser.marker.style = XL_MARKER_STYLE.NONE
va, ca = ch.value_axis, ch.category_axis
va.minimum_scale, va.maximum_scale, va.major_unit = 1.3, 2.6, 0.2
va.tick_labels.number_format = "0.0"
va.tick_labels.number_format_is_linked = False
ca.minimum_scale, ca.maximum_scale, ca.major_unit = 0, 20000, 5000
ca.tick_labels.number_format = "#,##0"
ca.tick_labels.number_format_is_linked = False
ca.has_major_gridlines = False
axis_title(va, "cross-entropy loss [nats/token]")
axis_title(ca, "training step")
text(s, 0.6, 6.45, 8.6, 0.3, "Before training: loss 7.61–7.64 for all three models (not shown).", size=12,
     color=MUTED)
text(s, 9.6, 1.55, 3.1, 0.4, "Final validation loss", size=16, color=NAVY, font=HEAD, bold=True)
for i, m in enumerate(MODELS):
    y = 2.15 + i * 1.45
    text(s, 9.6, y, 3.1, 0.7, f"{summ[m]['heldout_loss_after']:.3f}", size=36, color=SERIES[i], font=HEAD, bold=True)
    text(s, 9.6, y + 0.72, 3.1, 0.4, f"{SHORT[m]} model · {summ[m]['train']['tokens_seen'] / 1e6:.0f}M tokens",
         size=13, color=MUTED)

# ------------------------------------------------------------------ 8. perplexity + export check
s = new_slide("Bigger model, lower perplexity", notes=(
    "Held-out perplexity after pre-training, on the same validation windows for all models, falls from 6.34 to "
    "4.81 to 4.11. Every exported .bin was re-read and run through a NumPy port of llama2.c run.c: maximum logit "
    "difference to TensorFlow 1.2e-5 to 1.3e-5, identical top-1 token at every position."))
cd = CategoryChartData()
cd.categories = [f"{SHORT[m]} ({summ[m]['config']['n_params'] / 1e6:.2f}M)" for m in MODELS]
cd.add_series("held-out perplexity", [round(float(np.exp(summ[m]["heldout_loss_after"])), 2) for m in MODELS])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.4), Inches(7.0), Inches(5.3), cd)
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
box(s, 8.1, 1.55, 4.6, 5.1, name="Export check card")
text(s, 8.45, 1.8, 4.0, 0.5, "llama2.c export check", size=20, color=NAVY, font=HEAD, bold=True)
stat(s, 8.45, 2.45, 4.0, "≤ 1.3e-5", "max |run.c − TF| logit gap", None, color=SERIES[2], big_size=36)
stat(s, 8.45, 3.85, 4.0, "100 %", "same top-1 token", None, color=SERIES[2], big_size=36)
text(s, 8.45, 5.25, 4.0, 1.2, "Each .bin is re-read and executed by a NumPy port of run.c, then compared with the "
     "TensorFlow model.", size=13, color=MUTED)

# ------------------------------------------------------------------ 9. storage vs F
s = new_slide("Storage: the MCU budget needs quantized weights", notes=(
    "Model file size with every matrix at one bit-width (group-wise scales included). Against the MCU-class "
    "storage budget of 6 MiB: 1M fits at any width, 3M needs INT8 or lower, 8M needs INT4 or lower. The Pi-class "
    "budget of 32 MiB holds every model even in FP32."))
cd = CategoryChartData()
cd.categories = [SHORT[m] for m in MODELS]
for bt in (32, 8, 4, 3):
    cd.add_series("FP32" if bt == 32 else f"INT{bt}",
                  [float(next(r["storage_MB"] for r in budget if r["model"] == m and r["weight_bits"] == str(bt)))
                   for m in MODELS])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.4), Inches(7.9), Inches(5.3), cd)
gf.name = "Storage chart"
ch = gf.chart
style_chart(ch)
color_series(ch, ["104281", "256ABF", "3987E5", "86B6EF"], gap=60, overlap=-8)
log_axis(ch.value_axis, 0.1, 100)
labels(ch.plots[0], fmt="0.0", size=11)
axis_title(ch.value_axis, "model file [MiB, log scale]")
text(s, 9.0, 1.6, 3.7, 0.5, "Fits F = 6 MiB?", size=20, color=NAVY, font=HEAD, bold=True)
fits = [("1M", "any bit-width", SERIES[0]), ("3M", "INT8 or lower", SERIES[1]), ("8M", "INT4 or lower", SERIES[2])]
for i, (m, t, c) in enumerate(fits):
    y = 2.35 + i * 1.15
    box(s, 9.0, y, 3.7, 0.95, name=f"Fit {m}")
    text(s, 9.25, y + 0.15, 0.9, 0.65, m, size=26, color=c, font=HEAD, bold=True, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 10.2, y + 0.15, 2.4, 0.65, t, size=16, color=INK, anchor=MSO_ANCHOR.MIDDLE)
text(s, 9.0, 5.95, 3.7, 0.8, "Pi-class budget (32 MiB): every model fits, even FP32.", size=13, color=MUTED)

# ------------------------------------------------------------------ 10. RAM vs S
s = new_slide("RAM is the binding MCU limit", notes=(
    "MCU-class budget: weights stay in flash, so RAM holds the KV cache plus run-time buffers. With a full "
    "256-token FP32 cache no model fits 320 KiB. 1M fits with an INT8 cache; 3M needs an INT4 cache or a "
    "64-token window; 8M needs INT4 weights and a 64-token window. Closing this gap is the job of the KV step."))
combos = [("32", "256", "KV FP32, 256 tokens"), ("8", "256", "KV INT8, 256 tokens"),
          ("4", "256", "KV INT4, 256 tokens"), ("8", "64", "KV INT8, 64-token window")]
cd = CategoryChartData()
cd.categories = [SHORT[m] for m in MODELS]
for kv, ctx, lab in combos:
    cd.add_series(lab, [float(next(r["ram_KB"] for r in budget if r["device"] == "esp32s3" and r["model"] == m
                                   and r["weight_bits"] == "4" and r["kv_bits"] == kv and r["context"] == ctx))
                        for m in MODELS])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.4), Inches(7.9), Inches(5.3), cd)
gf.name = "RAM chart"
ch = gf.chart
style_chart(ch)
color_series(ch, SERIES, gap=60, overlap=-8)
log_axis(ch.value_axis, 10, 10000)
labels(ch.plots[0], fmt="#,##0", size=10)
axis_title(ch.value_axis, "inference RAM [KiB, log scale]")
stat(s, 9.0, 1.55, 3.7, "320 KiB", "MCU-class RAM budget S", "weights in flash; RAM = KV cache + buffers",
     color=NAVY)
bullets(s, 9.0, 3.6, 3.7, 3.0, [
    [("1M: ", {"bold": True}), ("fits with an INT8 cache", {})],
    [("3M: ", {"bold": True}), ("INT4 cache or 64-token window", {})],
    [("8M: ", {"bold": True}), ("needs a 64-token window", {})],
], size=15, name="RAM fits")

# ------------------------------------------------------------------ 11. latency LUT
s = new_slide("Latency LUT: fewer bits is not always faster", notes=(
    "Every decode kernel is timed once per device; per-layer latency is a sum of kernels. Left: one 256 to 704 "
    "matvec (the 8M model's W1) on two x86 CPUs. INT8 is fastest on both; INT4 and INT3 pay for unpacking, and on "
    "Kaggle's CPU they are as slow as FP32. Right: attention per decode step; the plain-C INT8 / INT4 caches "
    "dequantize every element and are slower than FP32. These are x86 numbers, not the edge device."))
k = {}
for dev in ("kaggle_cpu", "local_pc"):
    for r in read_csv(RES / "latency_lut" / f"lut_{dev}_kernels.csv"):
        k[(dev, r["op"], r["bits"], r["a"], r["b"], r["c"])] = float(r["median_us"])
cd = CategoryChartData()
cd.categories = ["FP32", "INT8", "INT4", "INT3"]
for dev, lab in (("kaggle_cpu", "Kaggle CPU"), ("local_pc", "Local PC")):
    cd.add_series(lab, [k[(dev, "matvec", b, "256", "704", "0")] for b in ("32", "8", "4", "3")])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.4), Inches(6.0), Inches(4.9), cd)
gf.name = "Matvec latency chart"
ch = gf.chart
style_chart(ch)
color_series(ch, SERIES[:2], gap=70, overlap=-8)
labels(ch.plots[0], fmt="0", size=11)
axis_title(ch.value_axis, "µs per 256→704 matvec")
cd = XyChartData()
for j, kv in enumerate(("32", "8", "4")):
    ser = cd.add_series(f"KV {'FP32' if kv == '32' else 'INT' + kv}")
    for c in (32, 64, 128, 256):
        ser.add_data_point(c, k[("kaggle_cpu", "attention", kv, "8", "32", str(c))])
gf = s.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER_LINES, Inches(6.9), Inches(1.4), Inches(5.8), Inches(4.9), cd)
gf.name = "Attention latency chart"
ch = gf.chart
style_chart(ch)
for i, ser in enumerate(ch.plots[0].series):
    ser.smooth = False
    ser.format.line.color.rgb = rgb(SERIES[i])
    ser.format.line.width = Pt(2.25)
    ser.marker.style = XL_MARKER_STYLE.CIRCLE
    ser.marker.size = 7
    ser.marker.format.fill.solid()
    ser.marker.format.fill.fore_color.rgb = rgb(SERIES[i])
    ser.marker.format.line.color.rgb = rgb(WHITE)
ch.category_axis.minimum_scale, ch.category_axis.maximum_scale, ch.category_axis.major_unit = 0, 256, 64
ch.category_axis.has_major_gridlines = False
axis_title(ch.category_axis, "cached tokens (Kaggle CPU, 8 heads × 32)")
axis_title(ch.value_axis, "µs per decode step")
text(s, 0.6, 6.4, 12.1, 0.45, "Measured on x86 CPUs (Kaggle and the local PC), not on the edge device. "
     "The allocation step should use the measured table, not bit-width, as its latency model.", size=13,
     color=MUTED)

# ------------------------------------------------------------------ 12-14. k-means weight clustering
import ppt_clustering as pcl  # noqa: E402

pcl.slide_method()
pcl.slide_quality()
pcl.slide_speed()

# ------------------------------------------------------------------ 15. takeaways
s = new_slide("Takeaways and hand-off", dark=True, notes=(
    "Step 0 is complete: three verified base models, a held-out calibration set, explicit device budgets and a "
    "measured kernel latency table, plus k-means weight clustering as a new size option. These are the inputs to "
    "sensitivity profiling and budget-driven allocation."))
cols = [("Base models ready", "Perplexity 6.34 / 4.81 / 4.11; llama2.c exports verified against TF.", SERIES[0]),
        ("Budgets show the gap", "Storage forces quantization; RAM (KV cache) is the binding MCU limit.", SERIES[1]),
        ("Measure latency", "Lookup matmul is not faster than a well-compiled INT4; measure device and compiler.",
         SERIES[2]),
        ("Clustering pays in size", "8M k-means 16: 11 % smaller than INT4 for +0.11 PPL; far better than INT3.",
         SERIES[3])]
for i, (h, b, c) in enumerate(cols):
    x = 0.6 + i * 3.08
    box(s, x, 1.65, 2.85, 2.75, fill="1E2D52", name=f"Takeaway {i + 1}")
    dot = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.3), Inches(1.95), Inches(0.42), Inches(0.42))
    dot.fill.solid()
    dot.fill.fore_color.rgb = rgb(c)
    dot.line.fill.background()
    dot.shadow.inherit = False
    dot.name = f"Takeaway icon {i + 1}"
    text(s, x + 0.3, 2.55, 2.35, 0.75, h, size=18, color=WHITE, font=HEAD, bold=True)
    text(s, x + 0.3, 3.3, 2.35, 1.1, b, size=14, color="CFD6E6")
text(s, 0.6, 4.75, 12.1, 0.45, "What the next steps receive", size=18, color=WHITE, font=HEAD, bold=True)
text(s, 0.6, 5.2, 12.1, 1.2, ["Calibration set + .bin models → Step 1 sensitivity profiling",
                               "Latency LUT + device budgets (F, S, T) → Step 2 budget-driven allocation",
                               "k-means codebooks (k = 16 / 8) → candidate option for Steps 1–2 (not carried over yet)"],
     size=15, color="CFD6E6", spacing=4)

prs.save(OUT)
print("wrote", OUT, len(prs.slides), "slides")
