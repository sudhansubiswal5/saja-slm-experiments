# Corrected text for the 9 Dec paper (proposed, not applied)

For each item: where it is in `latest_paper_2026-12-09.pdf`, the current sentence, the replacement, and the source. Row numbers
refer to `PAPER_NUMBER_CHECK.md`. The Overleaf source of this PDF was not in the package, so nothing was applied; paste these
into Overleaf. Part A is needed whatever setting the paper keeps. Part B is only for the full v3 setting (with k16 / k8).

## Part A: needed in any case

**A1. Latency table (rows 20, 30, 56, 63). Sec. IV-A, IV-C, IV-F, contribution 2.**
- IV-A, now: "latencies come from a table of 354 decode kernels measured on an x86 CPU."
  New: "latencies come from a table of 354 decode kernels compiled with zig cc and measured on an x86 CPU."
  *(Source: Step 2 v3 `off`, zig cc LUT. If the paper keeps the gcc table instead, say "gcc" and keep the old numbers, but then
  the F20_T25 result is an artefact of gcc's slow INT4 kernel, Step 2 S8.)*
- IV-C, now: "Under F20_T25, the solver prunes heads, removes a block or factorizes MLPs and keeps 8-bit weights, because 4-bit
  kernels are slower on the latency table; the cost of a 75% latency cut is +50.3, +12.7 and +4.5."
  New: "Under F20_T25 the latency budget binds only for the 1.07M model (6.259, +0.68 over FP32 against +0.41 at F20); for the
  3.05M and 7.75M models the F20 allocation already meets it. With an earlier kernel table built with gcc, whose 4-bit kernel was
  about three times slower, the same budget forced 8-bit weights, head pruning, block removal and SVD and cost +50.3, +12.7
  and +4.5: the latency budget is only as good as the kernel table."
  *(Source: `05/files.csv` F20_T25 / F20 / F20_T25_orig weights-only; Step 2 S8, M6.)*
- IV-F, now: "…and from 18.50 to 16.95 (3.05M, F20 T25)". New: drop this example; keep "from 5.157 to 5.096 (7.75M, F12)".
- Contribution 2 and III-B, now: "allocation over four compression families". New: "allocation over four compression families
  (bit-width, heads, SVD rank, block removal); with our kernel table SVD and block removal were never selected, so bit-width
  and head pruning decide every reported budget."  *(Source: Step 2 M2, 15 of 15 cases.)*
- IV-F, "each ILP solves to optimality in at most 7.5 s" → "every ILP (2,280 solves) is proven optimal, the first solve in at
  most 1.8 s on a 2.0 GHz Xeon". *(Step 2 S1, zig cc.)*

**A2. Whole-allocation ranking (row 26). Sec. IV-B, last two sentences.**
Now: "Summed over whole allocations, the KL score ranks 60 budgeted allocations per model at ρ of 0.987–0.994, but the 15
near-equal allocations of F12 only at 0.77–0.84, which is where refinement matters."
New: "Summed over whole allocations, the KL score ranks the budgeted allocations of each model at ρ of 0.993–0.998 and the
near-equal allocations of F12 at 0.979–0.996 (held-out PPL on 128 windows)."
*(Source: `02/fidelity.csv`, KL cost with k16 / k8 in the option space. If the paper stays without k16 / k8, this pool does not
exist in v3; then write "0.987–0.994 and 0.77–0.84 for allocations from an ILP with the relative logit error as cost" and do not
use it to motivate refinement.)*

**A3. Packed file and decoder (rows 43, 44). Sec. IV-D, last sentence.**
Now: "The packed files match the resource model to the byte, and a NumPy decoder that runs them with a real packed ring buffer
agrees with the simulation on 99.4–100% of greedy tokens."
New: "The exported runtime files equal the runtime-file byte model of the ILP to the byte (42 of 42), and a C runtime with a
packed ring buffer reproduces the simulated perplexity of all 52 files within 0.0007 on 256 held-out windows (x86, scalar
kernels)."
*(Source: Step 4 A2, A3; `05/sizes.csv`, `05/runtime.csv`. The `.saja` container is 5.3–22.5 KB larger than the weights-only
model; do not say it matches.)*

**A4. Distillation (rows 60, 61). Sec. IV-F.**
Now: "An optional 300-step KL distillation closes 77–92% of the gap to FP32 at F12 and F20 T25 and lowers the 7.75M MCU file
from 4.085 to 3.718"
New: "An optional 300-step KL distillation closes 76–86% of the gap to FP32 at F12 (three seeds within 0.6 points) and 31–77%
at F20 and F20_T25, and lowers the 7.75M MCU file from 4.085 to 3.716"
*(Source: Step 4 A6, `05/kd.csv` seed 0; `05/files.csv`.)*

**A5. Cache design wording (rows 16, 17). Sec. III-C.**
- Now: "keys are quantized per channel with static scales calibrated by a per-channel MSE clip search". New: "keys are
  quantized per channel with static absmax scales" *(if the files are re-made)* — or keep the sentence and add "(the clip search
  did not lower held-out perplexity)". *(Step 3 V2.)*
- Now: "a candidate set C of bounded caches with s = 4". Keep, and in IV-F replace "attention sinks gave no benefit on our
  models" with "the four sink tokens cost 0.002–0.036 perplexity at equal cache length (all intervals above zero); we keep them
  for comparability with StreamingLLM". *(Step 3 V2, finding 2.)*

**A6. Raspberry Pi provenance (rows 5, 12, 46-53). Abstract, contribution 3, Sec. IV-E, Table IV caption, conclusion.**
- Add to IV-E, first sentence: "The device runs use the files of an earlier allocation with the relative logit error as the
  score (same option set and byte model); the KL allocations were checked with the same C runtime on x86 (Sec. IV-D)."
- Table IV caption: replace "MCU rows of the 3.05M and 7.75M models are files of the relative-logit-error allocation" with
  "All rows are files of the relative-logit-error allocation".
- Row 49: add "measured against the earlier gcc kernel table" after "the x86 table ranks the measured latencies of 18 files".

**A7. Same-device baselines from the 16 Dec Pi run (new; Sec. IV-E, after the TFLite sentence).**
"In the same runtime, the F15 files have lower perplexity than uniform 3-bit files by 5.55, 2.30 and 1.04, although they are
17–19% larger, and run in 0.73–0.82 of their time. Against llama.cpp (commit 3f4c934, one core, FP32 KV cache), our runtime with
8-bit activations is 2.39–2.71× faster at the same weight bit-width; at 8 bits the perplexity is equal, while llama.cpp's Q4_0 has
0.03–0.18 lower perplexity than our INT4 with 8–10% smaller files."
*(Source: `06/comparison.csv`, `06/verdicts.json` R7a-R7d; Step 5 v3 plan verdicts.)* The abstract's TFLite comparison can then
be replaced by the llama.cpp one, which a reviewer will trust more (Reviewer risk sheet R7).

**A8. Abstract qualifier (rows 3, 11).**
Now: "…and a Hessian-trace allocation at the tightest budgets." New: "…and a Hessian-trace allocation at the tightest storage
budget (by 1.1–8.0 points at 12%, and by 1.1–3.8 points when the Hessian allocation gets the same refinement)."  *(Source: `03/baselines.csv` `off`, hessian_ilp and
hessian_ilp_refined.)*

## Part A, unsupported numbers: trace them or remove them

These may be right, but no file in the package holds them. Before submission, find the file on the PC or remove the number.

| Row | Number | Where to look |
|---|---|---|
| 6 | 1,196 KiB KV + activations at uniform 8-bit cache | Step 0 budget check (`08/step0_setup/reports/`) |
| 14 | +250.7 for removing the first block | `02/details/<8m>/sensitivity_table.csv` (drop rows) |
| 15 | 193–513 choices per block | Step 2 v3 code / logs |
| 24 | random scores 0.00 ± 0.13 | v1 Step 6 `proxies_spearman.csv` |
| 31 | KL ≥ relative logit error in 11 of 12 | v1 `STEP6KL_REPORT.md` |
| 32 | top-1 agreement 75 / 84 / 88 %, KL 0.25 / 0.12 / 0.07 | v1 Step 6 |
| 41 | beats Hessian ILP by 0.18 at the MCU budget (8M) | Step 3 v3 `comparisons.csv` |
| 58 | refinement ≤ 42 s | Step 2 v3 `solves.csv` |

## Part B: only if the paper adopts the full v3 setting (with k16 / k8)

- III-B options: add "and k-means codebooks with 16 or 8 entries (k16 / k8) for any matrix", and change "67, 129 and 228" to
  "85, 155 and 266".
- Table I: the "All" column becomes 0.998 / 0.998 / 0.997 (KL), 0.990 / 0.990 / 0.978 (relative logit error), 0.975 / 0.950 / 0.931
  (Hessian); add a k16 / k8 column 0.996 / 0.998 / 0.980. Text: Fisher 0.971–0.989, Hessian 0.931–0.975.
- Table II: SAJA F20 / F15 / F12 become 5.907 / 6.245 / 6.949 (1M), 4.328 / 4.462 / 4.753 (3M), 3.631 / 3.694 / 3.896 (8M);
  the gains over the no-codebook allocation are −0.106 to −9.293 (all CI < 0) and replicate on 5,888 unseen windows.
- Hessian comparison: "after the same refinement the Hessian ILP is within 0.013 of SAJA at every storage budget; on the MCU
  budget SAJA is better by 0.11–3.74 for 3.05M (8-bit cache) and 7.75M". The abstract's "beats a Hessian-trace allocation at
  the tightest budgets" must then say "at the MCU budget".
- Refinement: "5 of 24 improve and one worsens slightly (1.07M F20, +0.004 on unseen windows)".
- MCU 8M: the selected scheme becomes K4/V8 4+60 with 5 k16 MLPs, 6,277,376 B, 3.832 (−0.013 against the same scheme without
  codebooks), so the near-tie failure of the selection rule disappears for this model. The paragraph on the tie then describes
  the no-codebook run.
- The 8M MCU file with codebooks has never run on the Pi; its timing would need a Pi (see `../PI_DEPENDENCIES.md`).

All Part B numbers: `03/STEP2_V3_RESULTS.md` tables, `02/spearman_v3.csv`, `04/STEP3_V3_RESULTS.md` V6.
