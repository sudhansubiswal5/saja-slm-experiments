# LLM compression (SAJA): project context

Rebuilt on 2026-12-09 from the files in `Desktop\llm_compression` and `Desktop\Llm_evaluation`, the local git history,
and the project's saved notes. Upload this file to the new "LLM compression" project as knowledge, so Claude starts
with the full picture.

## Paste into the project instructions

> This project is Sudhansu's research on compressing small decoder language models for edge devices. The method is
> called SAJA and is his own. The paper is "Sensitivity-Aware Joint Compression Allocation for Decoder Small Language
> Models under Edge Device Budgets", and the goal is an original publication. The base papers are MCUBERT and Deeploy.
> All model code runs as Kaggle notebooks (TensorFlow, GPU T4 x2): there is no local TensorFlow on the PC. For every
> step, write the plan, checks and pass rules before the code, keep a log, and check results with an independent audit
> script. Never change the pass rules after a run. Every number in the paper must trace to a result file and say which
> score and LUT it was measured with. Read `LLM_compression_project_context.md` first.

## The research

- **Question:** given a device budget (storage, RAM, ms/token), which compression choice should each layer get?
- **Models:** three Llama-style decoders trained from scratch on TinyStories.

  | Model | dim / layers / heads | Params | FP32 held-out PPL |
  |---|---|---|---|
  | tinystories-1m | 128 / 4 / 4 | 1.07 M | 5.575 |
  | tinystories-3m | 192 / 6 / 6 | 3.05 M | 4.197 |
  | tinystories-8m | 256 / 9 / 8 | 7.75 M | 3.564 |

- **Budgets:**
  - Raspberry Pi 3 B+ (used for allocation): 32 MB storage, 64 MB RAM, 25 ms/token. Timings were measured on a
    Raspberry Pi 4, not a 3 B+.
  - ESP32-S3: 6 MB flash, 320 KB SRAM, 200 ms/token. No board was used; only exact byte counts are reported.
  - Storage-only scenarios F30 / F20 / F15 / F12 (% of FP32 size) and the latency scenario F20_T25.
- **Evaluation:** held-out PPL on 512 windows of 256 tokens from TinyStories validation (131k tokens). In v3 there is
  also a second, unseen set of 5,888 windows.
- **Earlier plan:** the first notes named the NUCLEO-F767ZI board, Maykeye/TinyLLama-v0 and SRAM ≤ 512 KB /
  Flash ≤ 2 MB. The experiments moved to the three models and two budgets above.

## The method (N1–N4)

1. **N1, sensitivity profiling.** Options per layer: INT8 / INT4 / INT3 group-wise quantization, rank-r SVD of the MLP,
   head pruning, block drop, quantization of the tied embedding and, new in v3, k-means k16 / k8 codebooks. The score
   needs one forward pass per option:
   - v1: relative output-logit error.
   - v3: S(l, o) = KL(p ‖ pₒ), averaged over the calibration tokens.
2. **N2, joint allocation.** An exact ILP picks one option per layer:
   min Σ S·x subject to storage ≤ F, activations + Σ(KV + β·storage) ≤ RAM and Σ latency ≤ T.
   - Solver: SCIP through OR-Tools.
   - A greedy refinement on calibration PPL follows. In v3 it starts from both search paths, with and without k16 / k8.
   - Latency costs come from a LUT, a Kaggle-CPU proxy. v3 uses the zig cc LUT; the gcc LUT is kept as a comparison.
3. **N3, KV cache.**
   - Keys: per-channel INT4 with 1/16 INT8 outlier channels. Values: INT8.
   - Cache window: 4 attention sinks plus a ring window.
   - An exact byte model feeds the RAM constraint.
4. **N4, deployment.**
   - File formats: packed `.saja` and `.sajb` files.
   - C runtime with scalar and NEON kernels, a static memory planner and INT8 activations.

## Status by step

**v1: `Desktop\Llm_evaluation`, 9–13 Nov.** This folder is a git repo. Branch `experiments` is pushed to
`github.com/sudhansubiswal5/saja-slm-experiments` (last commit 84bb699 on 13 Nov). The other remote,
`llm-evaluation`, only has the initial commit from 2 Nov.

| Step | What | Status |
|---|---|---|
| 0 | Train models, llama2.c export, calibration set, budgets, latency LUT | Done. SLM-Bench added later and **not committed** |
| 1 | Sensitivity table, Hessian traces, Spearman validation | Done |
| 2 | ILP + refinement for 24 scenarios; k16 / k8 runs R0–R4 + validation | Done |
| 3 | KV-cache compression and re-allocation | Done |
| 4 | Packed `.saja` files, NumPy decoder, optional KD | Done |
| 5 | C runtime, Pi 4 measurements, TFLite / TFLM baseline, clustered kernels | Done |
| 6 | Tier-1 revision experiments (proxies, Hessian-ILP baseline, joint vs sequential, CIs, Pi re-validation) | Done. `step6kl` (S = KL) **not committed** |

**v3: `Desktop\llm_compression`, 23–25 Nov.** This folder is **not** a git repo and is **not** on GitHub.

| Step | Kaggle run | Status |
|---|---|---|
| Step 1 v3 | `step1v3` v2 | Done, all checks pass |
| Step 2 v3 | `step2v3` v2 (+ `step2v3scale`) | Done: verdicts S1–S9, ablation M2, ILP scale-up M3, latency sweep M6 |
| Step 3 v3 | `step3v3` v2 | Done: checks K1–K9 pass; verdicts V4 and V5 corrected |
| Step 4 v3 | `step4v3` v1, `step4v3cpu`, `step4v3diag`, `step4v3rt` | **Unfinished**, see below |
| Steps 5–6 v3 | none | Not started. No new Pi runs since 12 Nov, by decision |

**Step 4 v3, where it stopped (25 Nov):**
- **GPU run:** 8 of 10 checks pass. K6 and K7 fail by the rules written before the run.
- **K6 (data overlap):** 1 of 28,800 distillation windows overlaps the 512 held-out windows. The diagnostic places it
  at windows 83–84, with a shared run of up to 166 tokens (`results/diag/diag_k6.json`).
- **K7 (decoder vs simulation):** two files fail: 8M F15 distilled and 3M F20_T25_orig.
- **Diagnostic:** the `step4v3diag` run finished (`results/diag/diag.log` ends "DIAG OK"). It compares the decoder with
  one-ulp weight noise and a K8/V8 control. Its result was never written up.
- **Not done yet:**
  - The C runtime columns in `results/v3_run/runtime.csv` are empty: the `step4v3rt` results are not in the folder.
  - `STEP4_LOG.md` has no entry after the diagnostic run.
  - The verdicts in `STEP4_V3_PLAN.md` are not written.

## Headline results (v1, as in the experiments README)

- **Step 1:** S ranks single options against the measured ΔPPL at ρ 0.988 / 0.987 / 0.979. The Hessian score reaches
  0.955 / 0.947 / 0.932. S keeps ρ ≥ 0.98 with only 8–16 calibration stories.
- **Step 2:** the ILP + refinement beats uniform quantization at every budget.
  - At F15: 7.332 / 4.773 / 3.801 vs uniform INT3 12.885 / 7.078 / 4.837.
  - 8M at F12: 5.185. 8M on the ESP32-S3 with an INT4 KV cache: 6.207. Uniform quantization fits neither.
- **Step 3:**
  - An INT8 KV cache costs no PPL.
  - The bounded cache keeps PPL flat over 2,048 tokens.
  - 8M on the ESP32-S3: ΔPPL drops from +2.82 to +0.28 (PPL 3.848).
- **Step 4:** the 21 `.saja` files match the simulation exactly. KD closes 25–92 % of the gap to FP32.
- **Step 5 (Pi 4, one core):**
  - 8M esp32s3: 3.365 ms/token, 270 KB arena, PPL 3.848.
  - TFLite full-INT8 on TFLM: PPL 4.568 at 72.4 ms/token. SAJA: 3.415 at 3.37 ms/token on the same 128 windows.
- **Step 6:**
  - KL ranks options better than S (ρ 0.996–0.997).
  - The Hessian ILP ties at mild budgets but loses at F12: 8M 6.15 vs 5.18.
  - 95 % bootstrap CIs are about ±2.5 % of PPL.

## v3 findings that change the paper text

- **Score:** S = KL ranks options at ρ 0.997–0.998, above the relative logit error (0.981–0.988 without k16 / k8). On
  the v3 option set, Fisher measured 0.971–0.989 and the Hessian trace 0.931–0.975. The v3 text says 0.97–0.98 and
  0.93–0.96, so it needs correcting.
- **Whole allocations:** the v3 text says ρ 0.987–0.994 for budgeted allocations and 0.77–0.84 for near-equal F12
  ones. The v3 run with k16 / k8 and the KL cost measured 0.993–0.998 and 0.979–0.996.
- **k16 / k8 options:**
  - They lower PPL at F15 / F12 on every model: −0.106 to −9.293, all CIs < 0.
  - On unseen windows with fp16 scales at F12: −3.263 / −0.999 / −0.319. The old text said −0.36 for 8M.
  - With the zig cc LUT they give no latency gain. The gcc gains came from gcc's slow INT4 kernel.
- **Refinement:** improved 8 of 24 scenarios in the old setting. With k16 / k8 and on unseen windows there are a few
  small losses, e.g. 1M F20 +0.004.
- **Hessian-ILP baseline (with k16 / k8, after the same refinement):** within 0.013 PPL of SAJA at every storage
  budget. SAJA is clearly better on the MCU budgets for 3M kv8 and 8M kv8 / kv4.
- **Option families:** SVD and block drop change nothing in all 15 ablation cases. k16 / k8 decide the storage budgets,
  and head pruning decides the MCU budgets.
- **KV-cache design:** the MSE clip search and the 4 sinks do not help. The rule that picks the scheme with the lowest
  calibration PPL fails for 8M: it picks K4/V4 4+124 instead of K4/V8 4+60, costing +0.240 PPL.
- **Where the proposed text is:** each `STEPN_V3_RESULTS.md` ends with "Corrected text (proposed, not applied)".

## Paper versions

| Where | What |
|---|---|
| `Llm_evaluation\Sensitivity_Aware_Joint_..._Budgets.pdf` | Latest PDF (9 Dec) |
| `llm_compression\Research_Paper_7p_v2\` | 7-page IEEE version v2: Overleaf zip and `PAGE_FIT_GUIDE.md` (13 Nov) |
| `llm_compression\Research_Paper\`, `Research_Paper_7p\`, `SAJA_overleaf.zip` | Earlier 8- and 7-page versions |
| `Llm_evaluation\paper\` (+ `archive\ieee6p_2026-11-22`, `tecs_21p_2026-11-12`, `pre_step5`) | 6-page IEEE and 21-page TECS drafts |
| `Llm_evaluation\Methodology_Architecture_v3.docx` | v3 methodology text (source of the v3 claims) |

Two Claude chats on 15 Nov (number check and forensic audit, `SAJA_Forensic_Audit.xlsx`) list problems in the earlier
PDF. Example: the "tie at F20" claim contradicts Table IV.

## Other material

- `llm_compression\research_project\`: the CB-LUT proposal. It stores each weight matrix as indices into a
  k ≤ 16 codebook and computes with NEON `TBL` lookup tables. Its status is "awaiting approval": docs 01–09 and 9
  Mermaid diagrams, no code. The k16 / k8 clustering work started the same day (12 Nov).
- `Llm_evaluation\Literature_Review_final.xlsx` (12 Nov): the literature review. Next to it are `base_paper1.pdf`,
  `base_paper2.pdf`, `paper1–10.pdf`, `tiny_stories_paper.pdf` and `slm_evaluation_paper.pdf`.
- `Llm_evaluation\rpi_access.md`: Pi 4 board, OS, SSH and safe-shutdown notes.
- `Llm_evaluation\.claude\launch.json`: two local web GUIs, `llm-gui` (port 8000) and `llm-evals` (port 8070).
- Large archives in `llm_compression\`:
  - `saja-slm-experiments-main_latest.zip` (22 Nov, 365 MB)
  - `Research_Audit_part1–5.zip` (22 Nov)
  - `Llm_evaluation.rar` in `Llm_evaluation\` (12 Nov, 653 MB)

## Where to start a new chat

1. Read the step's plan (`STEPN_V3_PLAN.md`), then its log (`STEPN_LOG.md`), then its results
   (`results/v3_run/STEPN_V3_RESULTS.md`).
2. To continue: finish Step 4 v3 (download the `step4v3rt` output, write the K6 / K7 verdicts and the log entry). Then
   apply the corrected text to the paper.
