"""Shared layout, colours and chart helpers for the Step 0 decks (python-pptx only)."""
from __future__ import annotations

import copy
import csv
import json
from pathlib import Path

import numpy as np
from lxml import etree
from pptx import Presentation
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_AXIS_CROSSES, XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FOOTER = "Step 0 · Inputs and setup"
MODELS = ["tinystories-1m", "tinystories-3m", "tinystories-8m"]
SHORT = {"tinystories-1m": "1M", "tinystories-3m": "3M", "tinystories-8m": "8M"}

# palette: deep navy dominates (title / closing / headings), chart series follow the figure palette
NAVY, INK, MUTED, TINT, WHITE = "14213D", "1F2430", "5B6170", "EEF2F8", "FFFFFF"
SERIES = ["2A78D6", "EB6834", "1BAF7A", "EDA100"]
GRID = "D9DDE4"
HEAD, BODY = "Cambria", "Calibri"


def rgb(h):
    return RGBColor.from_string(h)


def read_csv(p):
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


summ = json.loads((RES / "reports" / "pretraining_summary.json").read_text())
data_sum = json.loads((RES / "data" / "data_summary.json").read_text())
budget = read_csv(RES / "reports" / "budget_check.csv")

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
prs.core_properties.author = "Sudhansu Biswal"


# ------------------------------------------------------------------ helpers
def text(slide, x, y, w, h, paras, size=16, color=INK, font=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, name=None, italic=False, spacing=6):
    """paras: str | list[str | list[(text, {opts})]]"""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    if isinstance(paras, str):
        paras = [paras]
    for i, p in enumerate(paras):
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.space_after = Pt(spacing)
        runs = p if isinstance(p, list) else [(p, {})]
        for t, o in runs:
            r = para.add_run()
            r.text = t
            f = r.font
            f.name = o.get("font", font)
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", italic)
            f.color.rgb = rgb(o.get("color", color))
    return tb


def bullets(slide, x, y, w, h, items, size=16, color=INK, name=None):
    tb = text(slide, x, y, w, h, [""], size=size, color=color, name=name)
    tf = tb.text_frame
    tf.paragraphs[0]._p.getparent().remove(tf.paragraphs[0]._p)
    for it in items:
        para = tf.add_paragraph()
        para.space_after = Pt(10)
        pPr = para._p.get_or_add_pPr()
        pPr.set("marL", str(Inches(0.28)))
        pPr.set("indent", str(-Inches(0.28)))
        bu = etree.SubElement(pPr, qn("a:buFont"))
        bu.set("typeface", "Arial")
        ch = etree.SubElement(pPr, qn("a:buChar"))
        ch.set("char", "•")
        runs = it if isinstance(it, list) else [(it, {})]
        for t, o in runs:
            r = para.add_run()
            r.text = t
            r.font.name = BODY
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", False)
            r.font.color.rgb = rgb(o.get("color", color))
    return tb


def box(slide, x, y, w, h, fill=TINT, line=None, shape=MSO_SHAPE.ROUNDED_RECTANGLE, name=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        s.name = name
    s.fill.solid()
    s.fill.fore_color.rgb = rgb(fill)
    if line:
        s.line.color.rgb = rgb(line)
        s.line.width = Pt(1)
    else:
        s.line.fill.background()
    s.shadow.inherit = False
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.08
    return s


def new_slide(title=None, dark=False, notes=None):
    s = prs.slides.add_slide(BLANK)
    bg = s.background.fill
    bg.solid()
    bg.fore_color.rgb = rgb(NAVY if dark else WHITE)
    if title:
        text(s, 0.6, 0.42, 12.1, 0.8, title, size=34, color=WHITE if dark else NAVY, font=HEAD, bold=True,
             anchor=MSO_ANCHOR.MIDDLE, name="Title")
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    n = len(prs.slides)
    if n > 1:
        text(s, 12.2, 7.0, 0.6, 0.3, str(n), size=11, color="9AA3B5" if dark else MUTED, align=PP_ALIGN.RIGHT,
             name="Slide number")
        text(s, 0.6, 7.0, 6, 0.3, FOOTER, size=11, color="9AA3B5" if dark else MUTED,
             name="Footer")
    return s


def style_chart(ch, legend=True, size=12):
    ch.has_title = False
    ch.font.name = BODY
    ch.font.size = Pt(size)
    ch.font.color.rgb = rgb(MUTED)
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.TOP
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(size)
        ch.legend.font.color.rgb = rgb(INK)
    try:
        va = ch.value_axis
        va.has_major_gridlines = True
        va.major_gridlines.format.line.color.rgb = rgb(GRID)
        va.major_gridlines.format.line.width = Pt(0.75)
        va.format.line.fill.background()
        va.tick_labels.font.size = Pt(size)
        ca = ch.category_axis
        ca.format.line.color.rgb = rgb("B8BEC9")
        ca.tick_labels.font.size = Pt(size)
        ca.has_major_gridlines = False
    except (ValueError, AttributeError):
        pass


def axis_title(axis, t, size=12):
    axis.has_title = True
    axis.axis_title.text_frame.text = t
    r = axis.axis_title.text_frame.paragraphs[0].runs[0]
    r.font.size = Pt(size)
    r.font.bold = False
    r.font.color.rgb = rgb(MUTED)
    r.font.name = BODY


def log_axis(axis, lo=None, hi=None):
    sc = axis._element.find(qn("c:scaling"))
    lb = etree.SubElement(sc, qn("c:logBase"))
    lb.set("val", "10")
    sc.remove(lb)
    sc.insert(0, lb)
    if lo is not None:
        axis.minimum_scale = lo
    if hi is not None:
        axis.maximum_scale = hi
    axis.crosses = XL_AXIS_CROSSES.MINIMUM  # bars grow up from the bottom of the log axis
    axis.tick_labels.number_format = "General"
    axis.tick_labels.number_format_is_linked = False


def color_series(ch, colors, gap=60, overlap=-10):
    plot = ch.plots[0]
    try:
        plot.gap_width = gap
        plot.overlap = overlap
    except AttributeError:
        pass
    for s, c in zip(plot.series, colors):
        s.format.fill.solid()
        s.format.fill.fore_color.rgb = rgb(c)
        s.format.line.color.rgb = rgb(WHITE)
        s.format.line.width = Pt(1)


def labels(series_or_plot, fmt="0.00", size=11, pos=XL_LABEL_POSITION.OUTSIDE_END):
    if hasattr(series_or_plot, "has_data_labels"):
        series_or_plot.has_data_labels = True
    dl = series_or_plot.data_labels
    dl.show_value = True
    dl.number_format = fmt
    dl.number_format_is_linked = False
    dl.font.size = Pt(size)
    dl.font.color.rgb = rgb(INK)
    dl.position = pos


def stat(slide, x, y, w, big, label, sub=None, color=NAVY, big_size=40):
    text(slide, x, y, w, 0.75, big, size=big_size, color=color, font=HEAD, bold=True)
    text(slide, x, y + 0.78, w, 0.35, label, size=15, color=INK, bold=True)
    if sub:
        text(slide, x, y + 1.12, w, 0.7, sub, size=13, color=MUTED)
