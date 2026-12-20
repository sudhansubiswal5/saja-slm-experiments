# Anticipated Reviewer Comments — Rejection & Major Revision Risks

Nov 11, 2026 · Sudhansu Biswal

## How to use this sheet

The biggest rejection risk for **SAJA** is scale: all evidence comes from three self-trained TinyStories decoders (1.07M–7.75M), judged by perplexity only, against uniform quantization only. The points below are written for the current draft (*SAJA: Sensitivity-Aware Joint Weight and KV-Cache Compression of Decoder Small Language Models under Edge-Device Budgets*, Sections 1–5, Steps 0–5).

Each point follows the same layout:

- **Likely comment** — what a reviewer or editor would write.
- **Problem** — why the comment is fair, tied to the draft.
- **Solution** — what to change in the experiments or text.
- **Response line** — a short sentence for the rebuttal letter.

Severity: **R** = can lead to rejection on its own; **M** = typical major-revision request. Items are ordered most severe first inside each section.

## A. Rejection-level comments (R)

These nine points are the ones most likely to end in "reject". R1–R4 are the most common for a compression paper at this model scale.

1. **R1 — Toy scale, one dataset, self-trained models only**
    - **Likely comment:** "All results come from three 1–8M models the authors trained themselves on TinyStories. It is unclear if SAJA transfers to public models or real text."
    - **Problem:** Table 3 has only private checkpoints; perplexity is only on TinyStories validation. Reviewers cannot compare your numbers with any other paper.
    - **Solution:** Add at least one public family. Karpathy's llama2.c *stories15M / 42M / 110M* load directly into your pipeline (same format). For a second domain, add WikiText-2 perplexity, or one public SLM (e.g., Pythia-14M/70M) under the Raspberry Pi budget only.
    - **Response line:** "We added public llama2.c checkpoints (15M–110M) and WikiText-2; SAJA keeps its lead over uniform quantization (Table X)."
2. **R2 — Baselines are too weak**
    - **Likely comment:** "SAJA is compared only with uniform quantization and TFLite. Where are GPTQ, AWQ, HAWQ-v3, KIVI/KVQuant and structured-pruning methods?"
    - **Problem:** Section 4.1 baselines = best uniform setting, the ILP before refinement, and TFLite. OWQ, OneShot, LASER and ShortGPT-style depth pruning are cited in Table 1 but never run.
    - **Solution:** At the same storage budgets (F20/F15/F12) add: (a) GPTQ and AWQ at 3/4 bits; (b) HAWQ-v3-style ILP = your ILP with the Hessian-trace score instead of S (cheap, you already have the traces); (c) KIVI-2bit and StreamingLLM-only as cache baselines; (d) one structured-pruning method (depth pruning by PPL, as in [9]).
    - **Response line:** "Table X now compares SAJA with GPTQ, AWQ, a Hessian-ILP (HAWQ-v3 style) and KIVI at matched budgets."
3. **R3 — Novelty looks like a combination of known parts**
    - **Likely comment:** "ILP mixed precision (HAWQ-v3), per-channel key quantization (KIVI/KVQuant) and sinks + window (StreamingLLM) all exist. The contribution is engineering."
    - **Problem:** HAWQ-v3 (ILP) is not cited; only HAWQ-v2 [3] is. Table 1 omits the closest ILP prior work, which a reviewer will see as overclaiming.
    - **Solution:** Cite HAWQ-v3, HAQ and other budgeted mixed-precision searches. Make the new part explicit: *the KV-cache scheme is a variable inside the same ILP as the weights*. Prove it matters with a **joint vs sequential** ablation (weights first, then best cache; or cache first, then weights) at the 6 MB/320 KB budget.
    - **Response line:** "Sequential allocation gives +X PPL vs +0.28 for joint allocation (new Table X), which isolates our contribution."
4. **R4 — Microcontroller claim without a microcontroller**
    - **Likely comment:** "The paper sells TinyML and a 'microcontroller-class budget', yet no MCU was used and latency comes from an x86 Xeon table."
    - **Problem:** The abstract leads with the 6 MB / 320 KB result; Section 4.1 admits no MCU was used. The allocation LUT is x86; measurement is Cortex-A72. Reviewers read this as a mismatch between title and evidence.
    - **Solution:** Best: run the three MCU-budget files on a real board (ESP32-S3 with 8 MB PSRAM, or STM32H7), report ms/token and arena. If not possible: (a) rebuild the kernel LUT on the Pi 4 and re-run the allocation, so allocation and measurement use the same CPU; (b) reword to "MCU-class memory budget" everywhere and move the MCU claim to future work.
    - **Response line:** "The LUT is now measured on the target CPU; allocations changed in X of Y cases and PPL by ≤ Z."
5. **R5 — The ILP objective is unreliable; refinement does the real work**
    - **Likely comment:** "Section 4.6 reports that the summed score correlates with calibration perplexity at Spearman −0.85 to 0.73. Then the ILP optimum is not meaningful."
    - **Problem:** You report ρ = 0.98 for single options but the additive objective breaks for combinations. Refinement improved 11 of 24 cases (e.g., 6.679 → 6.207) and once raised held-out PPL (4.074 → 4.129).
    - **Solution:** Report a **multi-layer fidelity** test: ρ between summed S and measured PPL over random full allocations. Add pairwise interaction terms or a second ILP round with corrected costs (your α_l) and show it narrows the gap. Compare against a pure search baseline (evolutionary or greedy by PPL) with the same evaluation budget.
    - **Response line:** "With the α-corrected costs, ρ over full allocations rises from X to Y; SAJA beats an equal-budget evolutionary search."
6. **R6 — Self-reported failures in the main result**
    - **Likely comment:** "The method violates its own budget (3.05M file is 2,752 B over 6 MB) and misses a better 1.07M solution (5.577 vs 5.689)."
    - **Problem:** Both are written in Sections 4.4–4.5 and the Conclusion. Reviewers treat a budget violation as a correctness bug, not a limitation.
    - **Solution:** Both are cheap to fix. Add runtime metadata (tables + alignment, ~6.3 KB) to Eq. (4) and re-solve. Add full-context INT8 caches to the candidate set C and re-solve. Then delete these caveats.
    - **Response line:** "Eq. (4) now includes runtime metadata; all files meet the budget, and C includes full-context INT8."
7. **R7 — Unfair TFLite headline**
    - **Likely comment:** "'9.6× lower latency than TFLite' compares runtimes, not compression methods. TFLM runs reference kernels on a Cortex-A."
    - **Problem:** Section 4.5 already says the gap is "not due to compression alone", yet the abstract uses 9.6× as a headline.
    - **Solution:** Add a same-runtime comparison: uniform INT8 / INT4 files run in *your* C runtime vs SAJA files. Add llama.cpp (Q8_0, Q4_0) on the Pi 4 as a strong public edge baseline. Move the TFLite number out of the abstract or qualify it.
    - **Response line:** "In the same runtime, SAJA is X× faster than uniform INT8 at lower PPL; llama.cpp results are in Table X."
8. **R8 — Sensitivity score looks circular**
    - **Likely comment:** "A score built from output-logit error naturally correlates with perplexity. Comparing only against Hutchinson traces is a weak test."
    - **Problem:** Table 4 has one competitor. Logit-KL, Fisher, weight-MSE and activation-reconstruction error are standard cheaper proxies.
    - **Solution:** Add KL(logits), Fisher diagonal, weight-MSE, BRECQ-style block reconstruction and random to Table 4. Keep the claim to what wins: cost (8 stories, 0.13–0.16× Hessian time) plus ranking.
    - **Response line:** "Table 4 now has five proxies; S matches KL in ranking at X× lower cost / beats the others."
9. **R9 — Perplexity is the only quality metric**
    - **Likely comment:** "Perplexity on TinyStories says little about generation quality after compression."
    - **Problem:** No downstream or generation metric; 2,048-token streams use FP32 weights only.
    - **Solution:** Add (a) top-1 agreement and KL to the FP32 model; (b) LLM-judge story grades (grammar, consistency, creativity) as in the TinyStories paper on 50–100 prompts; (c) long-stream PPL with the compressed MCU files, not only FP32 weights.
    - **Response line:** "Generation quality and agreement metrics follow the PPL ranking (Table X)."

## B. Major-revision comments (M)

These points rarely sink a paper alone, but three or four together usually mean "major revision". Most are fixed with runs you can do on Kaggle and the Pi 4.

1. **M1 — No error bars or seeds**
    - **Likely comment:** "Differences such as 3.848 vs 3.775 or 4.271 vs 4.317 are small. Are they significant?"
    - **Problem:** Every number is a single run: one training seed, one calibration draw, one perplexity pass.
    - **Solution:** Bootstrap 95% CIs over the 512 held-out windows (no new runs needed). Repeat profiling + allocation with 3 calibration draws. Train a second seed of the 1.07M model (cheapest).
    - **Response line:** "All tables now show 95% bootstrap CIs; the ranking holds over three calibration draws."
2. **M2 — Missing component ablations**
    - **Likely comment:** "Which option family gives the gain: bits, heads, SVD or depth?"
    - **Problem:** Section 4.6 ablates calibration size, refinement, KV scheme and KD, but not the option space.
    - **Solution:** One table at F15 and at the MCU budget: bits only → + heads → + SVD → + depth → + KV joint. Also: measured LUT vs a bit-count latency proxy (does the measured table change the selection?).
    - **Response line:** "Table X shows each family's share; heads and the joint KV term give most of the gain under RAM limits."
3. **M3 — Will the ILP scale?**
    - **Likely comment:** "With 67–228 options the ILP solves in seconds. What about a 1B model with 22 layers and finer options?"
    - **Problem:** Solve times (0.01–4.73 s) are given only for tiny models; profiling grows with options × calibration passes.
    - **Solution:** Report variables, constraints and SCIP time vs option count, including a synthetic scale-up (e.g., 32 layers × 50 options). Give profiling cost as a formula (options × forward passes).
    - **Response line:** "The ILP for a 32-layer, 1,600-option problem solves in X s (new Fig. X)."
4. **M4 — Latency model is not validated**
    - **Likely comment:** "How well does the x86 LUT predict Pi latency? The F20_T25 times exceed the estimates."
    - **Problem:** Section 4.4 says the absolute Pi times exceed the estimates; the LUT uses a 128-token attention context while decoding uses 256.
    - **Solution:** Plot predicted vs measured ms/token for all 35 files with R² and mean error. Rebuild the LUT on the Pi (ties to R4) and show the error drops.
    - **Response line:** "Predicted vs measured latency: R² = X (x86 LUT), Y (Pi LUT)."
5. **M5 — No energy or power numbers**
    - **Likely comment:** "For an edge/TinyML venue, energy per token is expected."
    - **Problem:** Only latency, arena and RSS are reported.
    - **Solution:** Measure board power with a USB-C power meter (idle vs decode) and report mJ/token for Table 8 configurations. Keep the thermal guard (≤ 3 workers) and state it.
    - **Response line:** "Table 8 now includes energy per token; the MCU-budget 7.75M file uses X mJ/token vs Y in FP32."
6. **M6 — Latency budget results look broken**
    - **Likely comment:** "Under F20_T25 perplexity rises by +50.3 (1.07M, PPL 56.7). Why report an allocation that destroys the model?"
    - **Problem:** The 25% latency target is very aggressive for tiny models; Table 8 shows PPL 56.7 and 18.9.
    - **Solution:** Report a latency sweep (T = 75, 50, 35, 25%) as a Pareto curve PPL vs ms/token, and mark the feasible knee. This turns a weak row into a useful figure.
    - **Response line:** "Fig. X shows the latency–quality trade-off; at T = 50% the increase is only +X."
7. **M7 — Calibration and evaluation from one domain**
    - **Likely comment:** "Calibration and test both come from TinyStories. How sensitive is S to the calibration domain?"
    - **Problem:** Calibration stories are in-distribution; no out-of-domain check.
    - **Solution:** Re-profile with out-of-domain calibration text (e.g., WikiText or random tokens) and report ρ and final PPL.
    - **Response line:** "With WikiText calibration, ρ stays ≥ X and final PPL changes by ≤ Y."
8. **M8 — Reproducibility**
    - **Likely comment:** "Code, checkpoints and the C runtime are not released; Kaggle setup and compiler flags are partly given."
    - **Problem:** No availability statement; the hardware/software list is spread across sections.
    - **Solution:** Add a code and data availability statement (anonymous repo for review), a reproducibility table (hardware, OS, gcc flags, TF/OR-Tools versions, seeds, run times), and release the .saja files plus checkpoints.
    - **Response line:** "Code, models and scripts are at [anonymous link]; Table X lists every setting."
9. **M9 — Related work is thin and partly dated**
    - **Likely comment:** "Only 22 references. Missing GPTQ, AWQ, SmoothQuant, SqueezeLLM, HAWQ-v3, HAQ, SliceGPT, LLM-Pruner, ShortGPT, H2O, SnapKV, MCUNet/TinyEngine, MobileLLM, llama.cpp."
    - **Problem:** Several entries are still arXiv/misc (e.g., [9], [15]) where published versions may exist; BibTeX metadata gaps are open.
    - **Solution:** Add 15–20 verified references (each checked on the publisher page and approved by you before it goes in). Update preprints to their published venues. Add one paragraph on KV eviction (H2O, SnapKV) vs your fixed window.
    - **Response line:** "Section 2 now covers PTQ, mixed-precision search, structured pruning and KV eviction (18 new references)."
10. **M10 — Why such small models?**
    - **Likely comment:** "What real task needs an 8M-parameter story generator on a device?"
    - **Problem:** The introduction motivates by budgets, not by an application.
    - **Solution:** Add one paragraph of use cases (offline toys, keyword-to-text, on-device command parsing) and show the trend holds at 15M–110M (ties to R1).
    - **Response line:** "Section 1 now motivates three target applications; results at 110M are in Table X."
11. **M11 — Presentation and clarity**
    - **Likely comment:** "The paper is dense; the abstract is a list of numbers; Table 8 is hard to read."
    - **Problem:** Abstract has ~12 numbers; MB is used for 2^20 bytes; Table 8 columns collapse in the PDF text; two reference perplexities (5.575 vs 6.34) confuse readers.
    - **Solution:** Cut the abstract to 3 key numbers. Use MiB/KiB. Split Table 8 into memory and latency tables. Keep one reference PPL and move the pre-training values to a footnote. Add a one-line takeaway under each table.
    - **Response line:** "We shortened the abstract, switched to MiB/KiB and split Table 8."
12. **M12 — Distillation result is disconnected**
    - **Likely comment:** "KD improves 3.848 → 3.775. Why is it optional and reported apart from the main pipeline?"
    - **Problem:** Reviewers may see it as either a missing main result or unneeded content.
    - **Solution:** Either keep it as a short "retraining-free vs light KD" paragraph with its cost (300 steps, GPU time), or move it to an appendix.
    - **Response line:** "KD is now one paragraph with its cost; the retraining-free claim is unchanged."

## C. Editor desk-reject triggers (before review)

An editor can return the paper without review for format or policy reasons. The current PDF has four of these open.

1. **E1 — Draft template, not the venue template**
    - **Problem:** The PDF prints an empty header (",,") because `\acmConference{}{}{}` is blank; `\setcopyright{none}` and no CCS concepts.
    - **Solution:** Choose the venue first, then load its exact template (e.g., ACM sigconf with its `\acmConference`, CCS concepts, keywords) or switch to IEEE/Elsevier if the venue needs it.
2. **E2 — Page limit**
    - **Problem:** The PDF is 12 pages. Typical limits: DAC 6+1, ICCAD 8+refs, TinyML/edge workshops 4–6; journals (IEEE TCAD, ACM TECS) allow more.
    - **Solution:** Pick the venue now. For a conference, move Table 10, Table 12 (KD) and the ring-buffer timing to an appendix or supplement; for a journal, keep the length and add the new experiments.
3. **E3 — Anonymity**
    - **Problem:** Name, NIT Delhi affiliation and email are on page 1. Double-blind venues (most ACM/IEEE conferences) desk-reject this.
    - **Solution:** Use `\documentclass[sigconf,anonymous,review]{acmart}`; cite your own prior work in third person; use an anonymous code link.
4. **E4 — Scope fit**
    - **Problem:** The paper sits between NLP compression and embedded systems. An NLP venue will ask for larger models; a hardware venue will ask for an MCU.
    - **Solution:** Frame for a systems/embedded venue (edge AI, TinyML, design automation) and say in the first paragraph which community it serves.
5. **E5 — Text overlap and prior posting**
    - **Problem:** Similarity checkers (iThenticate) flag overlap with your own thesis, report or literature-review text, and with an arXiv copy.
    - **Solution:** Run a similarity check before submission; rewrite reused paragraphs; check the venue's arXiv policy.
6. **E6 — Missing statements**
    - **Problem:** No data/code availability, funding/acknowledgment or AI-assistance disclosure. Many venues now require the last one.
    - **Solution:** Add the statements the venue's checklist asks for.
7. **E7 — Figures and references**
    - **Problem:** Small pgfplots fonts (\tiny legends); dense tables; bibliography with arXiv/misc entries and missing metadata.
    - **Solution:** Use ≥ 7 pt fonts in figures, check grayscale readability, and complete every BibTeX entry (venue, pages, DOI).

## D. Pre-submission action checklist

Do Tier 1 first: it removes R5, R6, M1 and most desk-reject triggers in about a week, with no new hardware.

**Tier 1 — cheap, high impact (no new hardware)**

- [ ] Choose the venue and load its template, page limit and anonymous mode (E1–E3)
- [ ] Add runtime metadata to Eq. (4) and re-solve; all files within 6 MB (R6)
- [ ] Add full-context INT8 caches to the candidate set C and re-solve (R6)
- [ ] Bootstrap 95% CIs over the 512 held-out windows for every table (M1)
- [ ] Hessian-score ILP (HAWQ-v3 style) as a baseline using the existing traces (R2, R3)
- [ ] Joint vs sequential allocation ablation at the MCU budget (R3)
- [ ] Multi-layer fidelity: ρ of summed S vs PPL over random full allocations (R5)
- [ ] Add KL, Fisher, weight-MSE and random proxies to Table 4 (R8)
- [ ] Top-1 agreement and KL to FP32 for every compressed file (R9)

**Tier 2 — Kaggle and Pi runs (1–2 weeks)**

- [ ] GPTQ and AWQ at F20/F15/F12; KIVI-2bit as a cache baseline (R2)
- [ ] Public llama2.c stories15M/42M/110M + WikiText-2 perplexity (R1, M10)
- [ ] Rebuild the kernel LUT on the Pi 4, re-run allocation, plot predicted vs measured latency (R4, M4)
- [ ] Uniform INT8/INT4 files in your own runtime + llama.cpp Q8_0/Q4_0 on the Pi (R7)
- [ ] Option-family ablation table and latency-budget Pareto curve (M2, M6)
- [ ] Out-of-domain calibration check (M7)
- [ ] Energy per token with a USB-C power meter (M5)

**Tier 3 — strongest but costly**

- [ ] Run the MCU-budget files on a real microcontroller (ESP32-S3 with PSRAM or STM32H7) (R4)
- [ ] LLM-judge generation quality on 50–100 prompts (R9)
- [ ] Second training seed of the 1.07M model (M1)

**Writing pass (any time)**

- [ ] Related work: add HAWQ-v3, HAQ, GPTQ, AWQ, SliceGPT, ShortGPT, H2O, SnapKV, MCUNet, llama.cpp — each verified and approved before adding (M9)
- [ ] Abstract down to 3 key numbers; drop or qualify the 9.6× TFLite claim (R7, M11)
- [ ] MiB/KiB units, split Table 8, one reference PPL (M11)
- [ ] Code/data availability, AI-use disclosure, similarity check (E5, E6, M8)

Open question: which venue (conference or journal) is the target? It decides the page limit, anonymity and how many Tier 2 runs are needed.
