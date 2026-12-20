# Page-fit guide (SAJA, 7-page version v2)

Compile on Overleaf: upload `SAJA_7page_v2_overleaf.zip` (New Project → Upload Project), Compiler = pdfLaTeX,
then Recompile twice so citations and cross-references resolve. Target: **7 pages, reference [25] on page 7**.

Expected size: about 3,860 words of body text plus 6 tables, 3 figures and 1 algorithm. Measured against the earlier
8-page build, this should come to roughly 6.7–6.9 pages. No local LaTeX was available, so this is an estimate.

All knobs are in the preamble block marked `page-fit knobs`, or in the float named.

## If it renders 7.1–7.3 pages (the last references spill onto page 8)

Apply these in order and recompile after each one:

1. `\newcommand{\floatgap}{-2pt}` → `-6pt`. This trims space under all 10 floats, about 0.1 page in total.
2. `\setlength{\textfloatsep}{8pt plus 2pt minus 2pt}` → `5pt plus 1pt minus 2pt`. This affects text-to-float space.
3. In Fig. 2 (`fig:budget`) change `height=4.3cm` to `3.7cm`, and in Fig. 3 (`fig:longgen`) change `height=4.0cm`
   to `3.5cm`. Together these save about 1 cm per column.
4. Algorithm 1: add `\footnotesize` in place of `\small`, which saves about 4 lines.
5. As a last resort, delete Table VI (`tab:sota`) and the first paragraph of Section VI-G. This saves about 0.2 page
   and loses no measured result. Keep the limitations paragraph.

Do **not** change `\documentclass[journal]{IEEEtran}`, the font size or the margins.

## If it renders under 6.7 pages (page 7 is less than about two-thirds full)

1. `\floatgap` → `0pt` and `\textfloatsep` → `10pt plus 2pt minus 2pt`.
2. Fig. 2 height → `5.0cm` and Fig. 3 height → `4.6cm`.
3. If page 7 is still mostly empty, ask for one of these. Each one is already recorded in the experiment files:
   - Table of per-family Spearman ρ (quantization / SVD / heads / block drop; Step 6-A), about 0.15 page.
   - Table of depth vs width at matched parameters (Step 5 §4), about 0.12 page.
   - Fig. of ms/token over 1,024 generated tokens with the ring buffer (Step 5 §2), about 0.2 page.

## If it renders between 6.7 and 7.0 pages

Leave it. IEEE pages ending partway down the last column are normal.

## Checks after compiling

- The log shows no `Citation ... undefined` and no `Reference ... undefined` (25 citations, all present in
  `references.bib`).
- Overfull boxes: Table III (`tab:alloc`) and Table V (`tab:device`) are the widest. If either is reported overfull,
  lower its `\tabcolsep` by 0.3pt.
