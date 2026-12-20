# Stage 10 — Final validation (2026-11-11)

Manuscript: `main.tex` + `abstract.tex`, `introduction.tex`, `related_work.tex`, `methodology.tex`,
`experiments.tex`, `conclusion.tex`, `references.bib` (identical in the Overleaf project
https://www.overleaf.com/project/6af3583dab07deacb9960149). Scope: Steps 0–5 (Step 5 = Stage 11, see section 5).

## 1. LaTeX / Overleaf (verified by compiling on Overleaf, TeX Live 2026, pdfLaTeX + BibTeX)
| Check | Result |
|---|---|
| Compilation errors | 0 |
| Undefined citations / references | none |
| Duplicate labels | none (script check) |
| `\ref`/`\eqref` to missing labels | none |
| Cited keys missing from `.bib` | none |
| `.bib` entries never cited | none (21 entries, all cited) |
| Overfull boxes | none in the final compile (one 18.5 pt line in 4.4 fixed) |
| Pages | 9 (ACM sigconf, two columns) |
| Remaining warnings | ACM draft-mode notices (no CCS concepts, `printacmref=false`); BibTeX "missing pages / publisher" for entries whose metadata is not in the sources; underfull boxes; `\balance` note |
| Local = Overleaf | each file length compared after every write |

## 2. Scientific consistency (numbers re-checked against result files)
| Claim | Source | Status |
|---|---|---|
| ρ 0.988/0.987/0.979 vs Hessian 0.955/0.947/0.932 | step_1/results/spearman.csv | ✓ |
| Storage table (uniform / ILP / SAJA) | step_2/results/summary.csv | ✓ all 12 rows |
| F20_T25 PPL and latency 0.30/0.96/2.44 ms | step_2/results/summary.csv | ✓ |
| Summed-score ρ −0.85…0.73 over the 11 improved scenarios | step_2/results/STEP2_REPORT.md | ✓ (STEP2_RESULTS.md's "−0.85…0.41" covers only the tight-budget subset; not a contradiction) |
| MCU-class table (heads, KV, RAM, PPL) | step_3/results/summary.csv | ✓ |
| KV ablation ΔPPL, window, sinks | step_3/results/summary.csv (val PPL − FP32) | ✓ |
| Long generation, buckets 4.41/13.75/89–129; W124 4.00–4.48 | step_3/results/tinystories-8m/step3.json | ✓ |
| Byte model Eq. (7): 8M 30,592 B/layer × 9 = 275,328 B | step_4/results/summary.csv | ✓ |
| Files 4.07/5.99/5.92 MiB; 8M 5.0×, cache 17.1× | step_4/results/summary.csv | ✓ |
| KD table | step_4/results/summary.csv | ✓ |
| Abstract numbers | see 02_abstract_draft.md | ✓ |

## 3. Integrity checks
- No ESP32 hardware claim: the ESP32-S3 is named once (Sec. 4.1) only as the source of the budget values, with "no
  microcontroller was used in this work".
- Hardware: Table 8 (`tab:hw`) holds only "Pending"; abstract, introduction, 4.1, 4.4 and conclusion say the
  Raspberry Pi 4 Model B measurements are pending. No on-device number appears anywhere.
- Latency is always called an estimate from the x86 table; memory figures are called computed.
- Distillation is kept out of every retraining-free comparison and labelled "optional".
- Reported weaknesses: 1.07M full-context INT8 cache beats the selected scheme (C lacked it); calibration choice
  differs from the held-out best for 1.07M; sinks give no benefit; one refinement case raised held-out PPL.

## 4. Open items (need the author)
1. Affiliation: done (National Institute of Technology Delhi, Delhi, India; author email added).
2. Venue: CCS concepts and `printacmref` are required by ACM for the final version; left off for the draft.
3. BibTeX metadata: pages/publisher missing for several entries; only verifiable metadata was entered.
4. Hardware validation (Stage 11): done and approved by the author 2026-11-11 (section 5 below).
5. Overleaf: an empty `sections` folder is left in the project file tree (harmless).
6. Optional experiment: add full-context INT8 caches to the candidate set and re-run Step 3 for the 1.07M model.

## 5. Stage 11 — Step 5 (Raspberry Pi 4 Model B) integrated (2026-11-11)
Source: `step_5/results/STEP5_REPORT.md`, `summary.csv`, `pi/*.json`, `STEP5_LOG.md` (local = RAR, sizes checked).
Backup of the pre-Step-5 files: `archive/pre_step5/`.

| Change | Where |
|---|---|
| New 3.4 Edge Runtime (runtime file, NEON INT8/INT4/INT3 kernels, A8 mode, SIMD shapes, static arena, KV ring) + runtime box in Fig. 2 | methodology.tex |
| New 4.5 On-device Validation: setup, Table 8 `tab:hw` (filled, table*), correctness, latency, kernels, memory, ring buffer, Table 9 `tab:tinyml` (TFLite/LiteRT/TFLM baseline) | experiments.tex |
| 4.1 budgets/baselines, 4.4 device and latency-budget paragraphs point to the measured values | experiments.tex |
| Ablation: depth vs width pruning on the device (8M F30 variants) | experiments.tex |
| Abstract last sentence, intro (pending sentence → runtime; 4th contribution), conclusion (result + new limitations) | abstract/introduction/conclusion |
| New citation `david2021tflm` (MLSys 2021; checked on arXiv 2010.08678 and proceedings.mlsys.org) | references.bib |

Number checks (all against step_5 result files): runtime PPL = simulated within 0.001 for 35/35 files; A8 −0.01…+0.13 %;
argmax 99.4–100 %; MCU arena 163.1/259.2/270.4 KB; RSS 5.8/7.8/7.8 MB vs 5.9/13.8/32.4 MB; 8M MCU 3.37 ms vs Pi
config 11.77 ms (3.5×); F20_T25 0.44/1.25/2.71 ms = 23.6/22.3/23.1 % of the FP32-weight config; TFLite INT8 PPL
+24/+22/+44 %; SAJA MCU vs LiteRT INT8 3.81/5.39/9.63×, vs TFLM INT8 8.66/11.77/21.52×, arena 3.95/5.29/9.85×;
3M runtime file 6,294,208 B = 2,752 B over 6 MiB (metadata 6,336 B); all timed runs before the first throttle flag.

Integrity: all measured numbers are labelled Raspberry Pi 4 / Cortex-A72; no microcontroller latency is claimed (MCU =
exact byte counts only); the Pi 3 B+ of the Step 0 device table is not mentioned (budget values only); the TFLite
comparison states that part of the gap is runtime design; the 1.07M F15 case where TFLite INT8 is better is reported.

Compile (Overleaf, after Stage 11): 0 errors, 0 overfull boxes (one 16.6 pt line in the conclusion reworded), no
undefined references, 12 pages. Remaining warnings as before (draft-mode ACM notices, BibTeX metadata, underfull vboxes).
Untested/deferred in Step 5 (not in the paper): all-INT4 experiment, ESP32 board measurements.

## 6. Revision after Tier 1 + KL switch (2026-11-12)
Sources: step_6/results (Tier 1, S-based), step_6/results_kl (KL pipeline), step_6/results/pi (Pi re-measurement).
- Template: ACM TECS `acmsmall,review,anonymous` (ESWEEK 2027 journal track), `cmJournal{TECS}`, CCS concepts.
- Method: score = KL(p_FP32 || p_option); device storage = exact runtime-file bytes; C = bounded caches
  (K4/V4, K4/V8 x W 60/124/252; K8/V8 x W 124/252); selection by calibration PPL (kept even where it picks the
  held-out-worse scheme for 7.75M: 4.085 vs runner-up 3.846 - reported).
- New baselines / statistics: Hessian ILP (HAWQ-V3 style, new verified ref yao2021hawqv3 - awaits author approval),
  joint vs sequential, 95 % bootstrap CIs + paired tests, top-1 agreement and KL to FP32.
- Tables updated: 1 (HAWQ-V3 row, "Forward output KL"), 4 (KL / S_rel / Hessian), 5 (+ Hessian column), 6 (runtime
  file, first round INT8/INT4, runner-up, full-context), 8 (MCU rows = Step 6 measured files; caption says which rows
  are S-based allocations not re-measured under KL), 9 caption, 10 (KL calibration size), 12 (KD with KL files).
- Abstract v6, introduction, conclusion (limitations: joint = sequential on these models, selection near-tie, weak
  fidelity for near-equal allocations, unmeasured KL files) rewritten.
- Overleaf synced (all 8 files equal to local by length + djb2 hash); compile: 0 errors, 0 overfull boxes, no
  undefined references, 21 pages (single-column review format with line numbers).
- 2026-11-12: revision (incl. the HAWQ-V3 reference) approved by the author.

## 7. IEEE 7-page version (2026-11-12)
- IEEEtran conference, two-column, anonymous ("Anonymous Authors"; camera-ready block commented in main.tex);
  IEEEtran bibliography style. 21-page TECS version archived in archive/tecs_21p_2026-11-12/.
- Introduction and related work cut to ~1 column together (motivation figure, prior-art table removed); methodology
  condensed (overview figure kept); experiments keep Tables fidelity, storage, device (full width), Pi (full width),
  TFLite comparison and distillation; calibration-size, long-generation and KV ablations as text. Numbers unchanged.
- Overleaf synced (hash-verified); compile: 0 errors, 0 overfull, no undefined references, 6 pages incl. references.
- 2026-11-12: 6-page IEEE version approved by the author.
- 2026-11-12: aligned with the user's IEEE template (templateieee.pdf = IEEEtran bare_conf): visible author block (name, institution, city, email), \IEEEpeerreviewmaketitle, no keyword block, Acknowledgment section. Compile: 0 errors, 0 overfull, 6 pages.

## 8. Risk-sheet fixes (2026-11-22, user: "fix this" + "use overleaf and check infront of me")
- Text fixes in Overleaf (hash-verified = local): R4 'microcontroller-class memory budget'; R9 top-1 agreement / KL to FP32
  sentence (F15); M4 x86-vs-Pi latency check (18 files, rho 0.82, 0.7-3.0x error; computed from step_2 jsons and
  step_5/results/summary.csv); M10 use-case sentence; M11 MiB/KiB units; E6/M8 Data Availability + Use of AI Tools sections.
- Layout: Tables V (TFLite) and VI (KD) floated after the references -> folded back into the text (numbers kept).
- Compile: 0 errors, 0 overfull, no undefined references, 6 pages. Backup before the fixes: archive/ieee6p_2026-11-22/.
- Reviewer_Comments_Risk_Sheet.docx: dated status line under all 28 items (8 fixed, 11 partly, 7 open, 1 addressed,
  1 venue-dependent), 11 checklist boxes ticked; original kept in archive/Reviewer_Comments_Risk_Sheet_2026-11-11.docx.
- Statements added for the author to confirm: release of code/models with the camera-ready version; AI-use disclosure.
- 2026-11-22: Data Availability and Use of AI Tools sections deleted at the author's request (Overleaf = local; 0 errors, 6 pages). Risk sheet M8/E6 updated.
