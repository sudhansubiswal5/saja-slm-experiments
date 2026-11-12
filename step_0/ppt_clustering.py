"""Clustering slides shared by both Step 0 decks (k-means weight clustering, CLUSTERING_PLAN.md).

Each function adds one slide to ppt_common.prs; all numbers are read from results/clustering and the latency LUTs.
"""
from ppt_common import *  # noqa: F401,F403
from ppt_common import RES

CL = json.loads((RES / "clustering" / "summary.json").read_text())
REPEAT = {d: json.loads((RES / "latency_lut" / f"timing_repeat_{d}.json").read_text())["summary"]
          for d in ("kaggle_cpu", "local_pc")}
FMT_LABEL = {"w32": "FP32", "w8": "INT8", "w4": "INT4", "w3": "INT3", "wk16": "k-means 16", "wk8": "k-means 8"}


def ppl(m, method):  # perplexity from the loss, same rounding as the rest of Step 0
    return round(float(np.exp(CL[m]["methods"][method]["heldout_loss"])), 2)


def mib(m, method):
    return CL[m]["methods"][method]["MiB"]


def _arrow(slide, x, y, w=0.4, h=0.3, name="Arrow"):
    a = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x), Inches(y), Inches(w), Inches(h))
    a.fill.solid()
    a.fill.fore_color.rgb = rgb("9AA3B5")
    a.line.fill.background()
    a.shadow.inherit = False
    a.name = name


def _node(slide, x, y, w, h, title, sub, fill, name):
    b = box(slide, x, y, w, h, fill=fill, name=name)
    tf = b.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.1)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = title
    r.font.size, r.font.bold, r.font.name = Pt(15), True, BODY
    r.font.color.rgb = rgb(INK)
    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run()
    r2.text = sub
    r2.font.size, r2.font.name = Pt(12), BODY
    r2.font.color.rgb = rgb(MUTED)


def _num(slide, x, y, n, color):
    d = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(0.4), Inches(0.4))
    d.fill.solid()
    d.fill.fore_color.rgb = rgb(color)
    d.line.fill.background()
    d.shadow.inherit = False
    d.name = f"Step icon {n}"
    text(slide, x, y, 0.4, 0.4, str(n), size=14, color=WHITE, bold=True, align=PP_ALIGN.CENTER,
         anchor=MSO_ANCHOR.MIDDLE)


def slide_method():
    s = new_slide("Weight clustering: codebook + indices", notes=(
        "Each weight matrix is clustered on its own with 1-D k-means. The file stores a codebook of 16 or 8 float32 "
        "values per matrix and one 4-bit or 3-bit index per weight, with no per-group scales. In the matrix-vector "
        "product, a table of input times centroid is built once per input vector, so each output row needs only "
        "lookups and adds. The fastest kernel looks up two 4-bit indices at once from a byte-indexed table."))
    _node(s, 0.6, 1.75, 2.6, 1.3, "W  [N × K]", "float32 weights", "ECEDEF", "Clustering input")
    _arrow(s, 3.3, 2.25, name="Arrow k-means")
    text(s, 3.0, 2.65, 1.1, 0.4, "k-means", size=12, color=MUTED, align=PP_ALIGN.CENTER)
    _node(s, 4.0, 1.4, 2.7, 0.95, "codebook C", "16 or 8 float32 values", "D7F1E6", "Codebook")
    _node(s, 4.0, 2.5, 2.7, 0.95, "indices", "N × K × 4 or 3 bits", "DCE8F8", "Indices")
    text(s, 0.6, 3.75, 6.1, 0.4, "Stored per matrix", size=17, color=NAVY, font=HEAD, bold=True)
    m8 = "tinystories-8m"
    stat(s, 0.6, 4.25, 2.9, f"{CL[m8]['methods']['k16']['bits_per_weight']:.2f}", "bits per weight, k = 16",
         "index + codebook", color=SERIES[1], big_size=34)
    stat(s, 3.7, 4.25, 3.0, f"{CL[m8]['methods']['int4h']['bits_per_weight']:.2f}", "bits per weight, INT4 g32",
         "4-bit code + float16 scale per 32", color=SERIES[0], big_size=34)
    box(s, 7.2, 1.4, 5.5, 5.15, name="Lookup matmul card")
    text(s, 7.5, 1.6, 5.0, 0.45, "Matrix-vector product by lookup", size=19, color=NAVY, font=HEAD, bold=True)
    steps = [("Build the table once per input", "T[i][c] = xᵢ · C[c]   (K × k products)"),
             ("Each output row: look up and add", "yₙ = Σᵢ T[i][idxₙᵢ]   (no multiplies)"),
             ("Faster variant (k = 16)", "one byte = two 4-bit indices → one lookup per two weights")]
    for i, (h, f) in enumerate(steps):
        y = 2.3 + i * 1.3
        _num(s, 7.5, y, i + 1, SERIES[1])
        text(s, 8.1, y - 0.05, 4.4, 0.45, h, size=15, color=INK, bold=True)
        text(s, 8.1, y + 0.4, 4.4, 0.7, f, size=13, color=MUTED, font="Cambria Math")
    text(s, 7.5, 5.95, 5.0, 0.55, "8M W1 (256 → 704): multiplies drop from 180,224 to 4,096; the 180,224 "
         "lookups and adds remain", size=12, color=MUTED)


def slide_quality():
    s = new_slide("k-means 16: beats INT3, trails INT4", notes=(
        "Held-out perplexity after replacing every weight matrix, with no fine-tuning, on the Step 0 validation "
        "windows; k-means run to convergence; uniform baselines with float16 scales. Paired bootstrap tests: "
        "k-means 16 beats INT3 on all three models, and is 0.08 to 0.13 perplexity worse than INT4 on all three. "
        "For 8M it is 11 percent smaller than INT4. k-means 8 beats INT3 on 1M and 3M but loses on 8M."))
    cd = CategoryChartData()
    cd.categories = [SHORT[m] for m in MODELS]
    order = [("int4h", "INT4 g32"), ("k16x", "k-means 16"), ("int3h", "INT3 g32"), ("k8x", "k-means 8")]
    for key, lab in order:
        cd.add_series(lab, [ppl(m, key) for m in MODELS])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.4), Inches(7.6), Inches(5.0), cd)
    gf.name = "Clustering perplexity chart"
    ch = gf.chart
    style_chart(ch)
    color_series(ch, ["3987E5", SERIES[1], "86B6EF", "F2A07E"], gap=60, overlap=-6)
    labels(ch.plots[0], fmt="0.00", size=11)
    ch.value_axis.minimum_scale, ch.value_axis.maximum_scale, ch.value_axis.major_unit = 0, 16, 4
    axis_title(ch.value_axis, "held-out perplexity (lower is better)")
    text(s, 0.6, 6.45, 7.6, 0.4, "FP32 6.34 / 4.81 / 4.11 · fp16 scales · converged k-means · 95 % CIs within ±1 %",
         size=12, color=MUTED)
    rows = [("MiB", "1M", "3M", "8M")]
    for key, lab in order:
        rows.append((lab, *[f"{mib(m, key):.2f}" for m in MODELS]))
    tbl = s.shapes.add_table(len(rows), 4, Inches(8.6), Inches(1.5), Inches(4.1), Inches(2.6)).table
    s.shapes[-1].name = "Clustering size table"
    tbl.columns[0].width = Inches(1.55)
    for j in range(1, 4):
        tbl.columns[j].width = Inches(0.85)
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            cell = tbl.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb(NAVY if i == 0 else (TINT if i % 2 else WHITE))
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = v
            r.font.size, r.font.name = Pt(13), BODY
            r.font.bold = i == 0 or j == 0
            r.font.color.rgb = rgb(WHITE if i == 0 else INK)
    m8 = "tinystories-8m"
    saving = 1 - mib(m8, "k16x") / mib(m8, "int4h")
    gap = CL[m8]["bootstrap"]["pairs"]["k16 - int4"]
    stat(s, 8.6, 4.35, 4.1, f"−{100 * saving:.0f} % size", "8M: k-means 16 vs INT4",
         f"costs +{gap['diff']:.3f} PPL (95 % CI +{gap['ci95'][0]:.3f} to +{gap['ci95'][1]:.3f})",
         color=SERIES[1], big_size=30)


def slide_speed():
    s = new_slide("Lookup matmul is not faster than a good INT4 kernel", notes=(
        "Per-token latency of the 8M model with all weights in one format, mean of 5 runs per setup, summed from "
        "measured kernels. On the same Kaggle CPU the INT4 kernel takes 9.0 ms with gcc but 1.9 ms with zig cc, "
        "while the clustered kernel takes about 5.6 ms with both. So k-means 16 beat INT4 only against the slow "
        "gcc build of INT4; the earlier reading that speed depends on the CPU was wrong. INT8 is the fastest in "
        "every setup. Plain C on x86, not the edge device."))
    fmts = ["w32", "w8", "w4", "w3", "wk16", "wk8"]
    setups = [("kaggle_cpu", "gcc", "Kaggle CPU · gcc"), ("kaggle_cpu", "zig cc", "Kaggle CPU · zig cc"),
              ("local_pc", "zig cc", "Local PC · zig cc")]
    cd = CategoryChartData()
    cd.categories = [FMT_LABEL[f] for f in fmts]
    for dev, comp, lab in setups:
        cd.add_series(lab, [REPEAT[dev][comp]["tinystories-8m"][f]["mean"] for f in fmts])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.6), Inches(1.4), Inches(8.2), Inches(5.0), cd)
    gf.name = "Clustered speed chart"
    ch = gf.chart
    style_chart(ch)
    color_series(ch, SERIES[:3], gap=55, overlap=-6)
    labels(ch.plots[0], fmt="0.0", size=10)
    axis_title(ch.value_axis, "8M model, ms per token (mean of 5 runs)")
    text(s, 0.6, 6.45, 8.2, 0.4, "Single-threaded C on x86; clustered = fastest of cmatvec / lmatvec / lmatvec2",
         size=12, color=MUTED)
    g = REPEAT["kaggle_cpu"]["gcc"]["tinystories-8m"]["ratio_k16_over_int4"]
    z = REPEAT["kaggle_cpu"]["zig cc"]["tinystories-8m"]["ratio_k16_over_int4"]
    text(s, 9.2, 1.5, 3.5, 0.7, "k-means 16 time ÷ INT4 time, same Kaggle CPU", size=14, color=INK, bold=True)
    stat(s, 9.2, 2.3, 3.5, f"{g['min']:.2f}–{g['max']:.2f}", "built with gcc", "k16 faster: the gcc INT4 loop is slow",
         color=SERIES[0], big_size=30)
    stat(s, 9.2, 4.0, 3.5, f"{z['min']:.1f}–{z['max']:.1f}", "built with zig cc", "k16 slower in every run",
         color=SERIES[1], big_size=30)
    text(s, 9.2, 5.75, 3.5, 0.6, "INT8 is the fastest in every setup.", size=14, color=INK)
