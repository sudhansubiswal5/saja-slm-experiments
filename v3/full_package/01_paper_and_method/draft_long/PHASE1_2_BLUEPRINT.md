# Phase 1 (Document Analysis) and Phase 2 (Paper Blueprint)

Prepared 2026-11-13. Every number below is copied from the files named next to it. Nothing here comes from a new
experiment. Source repository: `saja-slm-experiments-main.zip`, cited below by its step folders (`step_N/...`).

---

## PHASE 1: Document inventory

### 1.1 Files analysed

| # | File | Role | Notes |
|---|---|---|---|
| 1 | `base_paper1.pdf` | Base paper 1 | **MCUBERT**, Yang et al., ICCAD 2024 (ACM/IEEE). DOI 10.1145/3676536.3676747 |
| 2 | `base_paper2.pdf` | Base paper 2 | **Deeploy**, Scherer et al., arXiv:2408.04413 (IEEE format, 2024) |
| 3 | `tiny_stories_paper.pdf` | Base paper 3 | **TinyStories**, Eldan and Li, arXiv:2305.07759 (2023) |
| 4 | `Literature_Review_Survey_final.xlsx` | Literature review | 10 papers + 1 "Proposed Work" row. Same content as `Literature_Review_final.xlsx` (checked with a diff). |
| 5 | `saja-slm-experiments-main.zip` | Experimental results | 1,259 files: Steps 0–6, code, logs, CSV/JSON results, 8 figure PDFs (Step 0 only) |

Other files in the folder that were **not** attached. I looked at them only to avoid conflicts:
- `paper/`: an existing IEEEtran draft (~4,850 words, 23 BibTeX entries, IEEE conference class) and a
  `SAJA_overleaf_project.zip`.
- `Sensitivity_Aware_..._Edge_Device_Budgets.pdf`: an earlier compiled draft.
- `templateieee.pdf`: the IEEEtran `bare_conf` demo, which suggests that the IEEE format is the intended target.

### 1.2 Base paper 1: MCUBERT (Yang et al., ICCAD '24)

| Aspect | Content |
|---|---|
| Problem | BERT-tiny/mini do not fit MCU Flash (≤2 MB) or SRAM (≤320–512 KB). Even INT8 BERT-tiny exceeds SRAM by 2.3× and Flash by 4.3×. |
| Key observations | (1) The embedding table holds >90 % of BERT-tiny's parameters. (2) The peak memory of MHA and MLP grows with sequence length. (3) Naive kernels (CMSIS-NN) add >30 % latency. |
| Method | A two-stage differentiable NAS over clustered low-rank embedding approximation (token clustering first, then rank ratios), KD-guided. Fine-grained tiling and re-ordering of MHA/MLP. A custom matmul kernel that exploits register locality and ILP. |
| Setup | GLUE (mainly MNLI), BERT-tiny/mini, NUCLEO-F746/F767/H7A3. |
| Results | Parameters −5.7× / −3.0×, peak memory −3.5× / −4.3×, ~1.5× lower latency than CMSIS-NN, >512 tokens in <256 KB SRAM. |
| Limitations relevant to us | **Encoder-only.** The authors say directly that decoder LMs with a KV cache are left for future work. The method needs NAS and fine-tuning. It reports no per-layer sensitivity analysis for quantization. |
| Structure | Intro → Related Works → Method (Motivation & Overview as "Observations 1–3", sub-methods, Algorithm) → Experiments (setup, component study, accuracy, memory and latency, ablation) → Conclusion. Includes a notation table and a prior-art comparison table. |

### 1.3 Base paper 2: Deeploy (Scherer et al., 2024)

| Aspect | Content |
|---|---|
| Problem | End-to-end deployment of an SLM on an MCU-class SoC that has no off-chip memory. |
| Method | A bottom-up DNN compiler (Frontend/Midend/Backend). It co-optimises tiling and static memory allocation with a constraint program (OR-Tools CP-SAT; 2D bin packing over tensor lifetimes) and handles KV-cache buffer lifetimes. |
| Model | The TinyStories Llama (`Maykeye/TinyLLama-v0`: d=64, 16 heads, 8 layers, d_ff=256). Uniform **8-bit PTQ** (QuantLib, TQT), I-BERT softmax, Hardswish. |
| Platform | Siracusa (RISC-V octa-core cluster + N-Eureka NPU, MRAM). |
| Results | 340 tokens/s, 490 µJ/token. KV caching gives 26× higher throughput. |
| Limitations relevant to us | A single uniform bit-width with no layer-wise sensitivity. It reports no quality metric under tighter compression. It needs a specialised heterogeneous MCU. It does not compress the KV cache itself; it only allocates it. |
| Structure | IEEE style: I Intro → II Related Work (A–C) → III Method → IV Model → V Platform → VI Results (A–F) → VII Conclusion. |

### 1.4 Base paper 3: TinyStories (Eldan and Li, 2023)

| Aspect | Content |
|---|---|
| Problem | Can very small LMs (<10 M parameters, even one Transformer block) produce coherent English? |
| Contribution | A synthetic story dataset (GPT-3.5/4, vocabulary of 3–4-year-olds) and an evaluation in which GPT-4 grades the stories. |
| Relevance | It is the **dataset** and **model family** of this work. It establishes that 1M–8M-parameter decoders are meaningful, which justifies the model sizes used here. |
| Limitations relevant to us | It does not study compression or deployment. |

**How the three papers support this work:** TinyStories provides the model scale and the data. Deeploy shows that a
TinyStories-class decoder *can* run on an MCU, but only with uniform INT8 and specialised hardware. MCUBERT shows
that MCU language-model deployment needs model-level compression *and* memory scheduling, but it stops at encoders.
The gap is a budget-aware, layer-wise compression allocation for **decoder** SLMs that treats the **KV cache** as
part of the memory budget.

### 1.5 Literature review (10 papers)

| # | Paper (year) | Where it supports the paper |
|---|---|---|
| L1 | Zhu et al., *Survey on Model Compression for LLMs* (2024) | Intro and Related Work: taxonomy (quantization, pruning, KD, low-rank). Its point that existing methods rely on manual design supports the gap. |
| L2 | Kim et al., *Shortened LLaMA* (2024) | Depth (block) pruning, and the depth-vs-width discussion (our Step 5 §4 ablation) |
| L3 | Lee et al., *OWQ* (2024) | Mixed precision driven by Hessian sensitivity. Contrast: our proxy needs only forward passes. |
| L4 | Park et al., *LUT-GEMM* (2024) | Lookup-table matmul for quantized LMs. Contrast for our codebook `tbl` kernel finding (on Cortex-A72, lookup ≈ INT4 speed). |
| L5 | Shao et al., *One-Shot Sensitivity-Aware Mixed Sparsity Pruning* (2024) | Sensitivity-driven allocation with Hutchinson Hessian traces. This is our closest methodological contrast. |
| L6 | Sharma et al., *LASER* (2023/ICLR'24) | Layer-selective SVD rank reduction. Supports including per-layer MLP SVD rank as an option. |
| L7 | Raffel et al., *T5* (2020) | Background on Transformer pre-training only (weak fit, see decision D7) |
| L8 | Rogers et al., *A Primer in BERTology* (2020) | Head redundancy and the compressibility of Transformers, which motivate head pruning |
| L9 | Yang et al., *MCUBERT* (2024) | Base paper 1 |
| L10 | Scherer et al., *Deeploy* (2024) | Base paper 2 |
| L11 | "Proposed Work" row | Gives the planned novelty. **Several of its targets were not carried out** (see §1.8). |

TinyStories (base paper 3) is **not** in the spreadsheet; it will be cited from the PDF.

### 1.6 Experimental results: what was actually done

**Models (Step 0).** Llama-style decoders trained from scratch on TinyStories: RMSNorm, RoPE, SwiGLU, tied
classifier, 2,048-token BPE vocabulary, 256-token context.

| Model | dim/layers/heads | Params | Train tokens | `.bin` size |
|---|---|---|---|---|
| 1M | 128/4/4 | 1,066,112 | 328 M | 4.3 MB |
| 3M | 192/6/6 | 3,049,920 | 492 M | 12.2 MB |
| 8M | 256/9/8 | 7,754,496 | 655 M | 31.1 MB |

- **Reference FP32 PPL (used from Step 1 on):** 5.575 / 4.197 / 3.564, measured on 512 held-out windows of
  256 tokens (131k tokens).
- **Calibration set:** 256 stories, removed from pre-training.

**Budgets (`step_0/device_budgets.json`).**
- Raspberry Pi 3 B+: F = 32 MB, S = 64 MB, T = 25 ms/token.
- ESP32-S3: F = 6 MiB flash, S = 320 KiB SRAM, T = 200 ms/token.
- Storage-ratio sweeps F30/F20/F15/F12, and F20_T25.

**Pipeline and key results.**

| Step | Content | Headline numbers |
|---|---|---|
| 0 | Training, export, latency LUT (354 kernels → 1,807 per-layer rows), budget check | INT4/INT3 plain-C kernels are **not** faster than INT8 (8M 256×704 matvec on Kaggle: 39 µs INT8 vs 210 µs INT4) |
| 1 | Forward-only sensitivity S(l,o) = ‖Y−Y_o‖²/‖Y‖²; options: w8/w4/w3, SVD rank, head pruning, block drop | Spearman ρ vs ΔPPL **0.988 / 0.987 / 0.979**; HAWQ-V2-style Hessian score 0.955 / 0.947 / 0.932. 8–16 stories: ρ ≥ 0.98 at 6–8× lower cost than Hessian traces. |
| 2 | Exact ILP (OR-Tools + SCIP) over 193/385/513 options per layer + greedy PPL refinement | Proven optimal in 0.01–4.7 s. Beats uniform quantization at every budget (8M F15 4.837 → 3.801; 3M 7.078 → 4.773; 1M 12.885 → 7.332). Refinement helps in 11/24 scenarios. |
| 3 | KV cache: per-channel INT4 keys + 1/16 INT8 outlier channels, per-token values, 4 sinks + ring window | INT8 KV is free. Bounded cache: flat PPL to 2,048 tokens with ~100× less memory. 8M ESP32-S3 ΔPPL **+2.82 → +0.28**. |
| 4 | Packed `.saja` files (21), NumPy reference decoder, KD (reported separately) | Bit-identical weights. ESP32-S3 files 4.07 / 5.99 / 5.92 MB. KD closes 25–92 % of the gap to FP32. |
| 5 | C runtime (scalar + NEON, INT8 activations), static arena planner, Pi 4 measurements, TFLite/TFLM baseline | 8M config selected for the ESP32-S3 budget, **measured on the Pi 4**: **3.365 ms/token, 270 KB arena**. TFLM INT8: 72.4 ms/token, 2.6 MB arena. PPL 3.415 vs 4.568 (128 windows). Device PPL = simulation. |
| 6 | Revision experiments | KL proxy ρ 0.996–0.997. Hessian-ILP ties at mild budgets and loses at F12 (8M 6.15 vs 5.18). **Joint = sequential at the MCU budget.** Exact runtime-file size model. Bootstrap CIs ≈ ±2.5 %. |
| Clustering (Steps 0/1/2/3/5) | k-means codebooks k16/k8 per matrix as extra options | Lower PPL at F15/F12 (8M F12 5.185 → 3.904). No gain where RAM binds. NEON `tbl` k16 kernel = INT4 speed (0.95–1.00 cycles/MAC ratio): a storage/quality gain, **not** a speed-up. |

**Lookup tables in this work.** The master prompt asks about "lookup table design". Two different lookup tables
exist here:
1. The **latency LUT**: measured per-kernel latencies that enter the ILP's T constraint.
2. The **codebook lookup**: k-means centroids indexed by 3/4-bit codes, implemented as a NEON `tbl` kernel.

The paper will keep these clearly separate.

### 1.7 Available figures and tables

- **Ready-made figure PDFs (Step 0):**
  - fig0 model architecture;
  - fig1 training curves;
  - fig2 quality and storage;
  - fig3 parameter breakdown;
  - fig4 latency LUT;
  - fig5 MCU RAM budget;
  - fig6 calibration lengths;
  - fig7 clustering vs uniform.
- **Steps 1–6 have no figures.** I propose to draw plots in LaTeX (pgfplots) **directly from the numbers in the
  result tables**. This presents existing data and creates no new results.
- **Architecture diagram:** `LLM_TinyML_Architecture.svg` and Mermaid sources exist in
  `llm_compression/research_project/architecture/`. I will check them against the actual pipeline before reusing
  them.

### 1.8 Inconsistencies and missing information (must be handled in the paper)

| # | Issue | Proposed handling |
|---|---|---|
| M1 | The budget names a **Pi 3 B+**, but all timings are from a **Pi 4 (Cortex-A72)** | Report "Pi 4" everywhere, and keep the Pi 3 B+ only as the source of the budget values. Say this in the setup and in the limitations. |
| M2 | **No ESP32-S3 board was used** | The ESP32-S3 appears **only** as a budget (F = 6 MiB, S = 320 KiB, from `device_budgets.json`). The only ESP32-related numbers reported are the byte counts written in the Step 3–6 files, each labelled "computed, no board". No ESP32 latency, energy, throughput or "runs on ESP32" claim. See §2.12. |
| M3 | **No energy measurements** at all | Do not compare with Deeploy's µJ/token. Make the comparison table qualitative for energy. |
| M4 | Quality is measured only as **TinyStories PPL**, top-1 agreement and KL. There is no WikiText-2, GLUE, BoolQ/PIQA or GPT-4 grading. | The literature review's "Proposed Work" row lists these targets. The paper will **not** claim them; they move to future work. |
| M5 | The "Proposed Work" row targets ≤512 KB SRAM / 2 MB Flash, STM32H7 and real boards | Not done. The paper uses the actual budgets: 320 KiB SRAM, 6 MiB flash. |
| M6 | Step 0 PPL (6.34/4.81/4.11) ≠ Step 1 PPL (5.575/4.197/3.564) | Use the Step 1 baselines throughout, and add one footnote explaining the different windows and precision. |
| M7 | Final ESP32-S3 allocations differ between Step 3/4 (e.g., 1M 5.689, and the 3M file is 2,752 B over 6 MiB in Step 5) and the **Step 6 re-solve** (1M 5.5753, full INT8 cache; 3M 5,870,272 B, fits) | Use the Step 6 re-solved, Pi-validated files as the final MCU results. Mention the earlier storage model's metadata omission as a lesson. |
| M8 | Step 6 shows that **joint = sequential at the MCU budget**, and that the ESP32 gain comes from the bounded per-channel cache | This weakens a strong "joint optimisation is better" claim. See decision D3. |
| M9 | Latency-constrained scenario (F20_T25) results depend on the compiler of the latency LUT (gcc vs zig cc: 8M PPL 8.24 vs 3.64) | Report it as a finding (a measured device LUT is required) and do not use F20_T25 as a headline. |
| M10 | Clustering is not in the Step 4–6 main pipeline. The clustered 8M ESP32 file is 28,992 B over 6 MiB. | Present clustering as an extension and evaluation of the option space, with its own subsection, and state this limitation. |
| M11 | The TFLite/TFLM baseline uses 128 windows. TFLM on a Cortex-A uses reference kernels. | State both in the table caption. |
| M12 | Author block, affiliation, funding, acknowledgements | Copy from the existing draft (Sudhansu Biswal, NIT Delhi) unless you say otherwise. |

---

## PHASE 2: Research paper blueprint

### 2.1 Proposed title (choose one, see D3)

- **A (recommended, honest about Step 6):** *SAJA: Sensitivity-Aware Compression Allocation for Decoder Small
  Language Models under Edge-Device Storage, Memory, and Latency Budgets*
- B (current draft title): *SAJA: Sensitivity-Aware Joint Weight and KV-Cache Compression of Decoder Small Language
  Models under Edge-Device Budgets*

### 2.2 Problem statement

A decoder SLM deployed on an edge device must satisfy three budgets at once: storage (weights), RAM (activations
plus a KV cache that grows with the context) and per-token latency. Existing compression applies one technique
uniformly, relies on costly second-order sensitivity, or targets encoder models without a KV cache. For each layer,
which combination of bit-width, head count, MLP rank, block removal and KV-cache scheme minimises the quality loss
while satisfying all three budgets? And can this combination be found cheaply, without retraining?

### 2.3 Research objectives

1. Find a forward-only, Hessian-free sensitivity measure that ranks per-layer compression options as well as the
   measured ΔPPL, at low calibration cost.
2. Formulate per-layer option selection under storage, RAM and latency budgets as an exactly solvable integer
   program, and correct its additive-cost error with a short end-to-end refinement.
3. Design a bounded, quantized KV cache that makes the RAM budget of a decoder SLM independent of the generation
   length.
4. Verify that the compressed models run as simulated on real hardware, and measure their latency and memory
   against a standard TinyML deployment path.

### 2.4 Contributions (every one tied to measured evidence)

1. **A forward-only sensitivity table** S(l,o) over 67/129/228 layer-option pairs.
   - ρ vs ΔPPL is 0.979–0.988, above a HAWQ-V2-style Hessian score (0.932–0.955).
   - With 8–16 calibration stories, ρ stays ≥ 0.98 at 6–8× lower cost than the Hessian traces.
   - Step 6 adds that a KL proxy is better still (0.996–0.997).
2. **A budget-constrained exact ILP** over quantization, head pruning, SVD rank, block drop (and k-means codebooks),
   with greedy refinement.
   - It beats uniform quantization at every budget with P(better) = 1.0 under a paired bootstrap.
   - It beats a Hessian-score ILP at tight budgets (8M F12: 5.18 vs 6.15).
3. **A bounded quantized KV cache:** per-channel INT4 keys with INT8 outlier channels, plus sinks and a ring window.
   - Memory is constant over 2,048 tokens, with ~100× less memory.
   - Under the 320 KiB RAM budget (computed bytes, no board), the 8M allocation keeps every attention head, at
     ΔPPL +0.28 instead of +2.82 (simulated PPL, Step 3).
4. **An end-to-end deployment path on a Raspberry Pi 4:** packed format, static arena planner and NEON runtime.
   - On the Pi 4, device PPL equals the simulation.
   - The 8M configuration selected for the MCU budget runs at 3.37 ms/token with a 270 KB arena **on the Pi 4**,
     against 72.4 ms/token and a 2.6 MB arena for TFLM INT8 PTQ (reference kernels, Pi 4), at better PPL (3.415 vs
     4.568, 128 windows).
5. **An honest evaluation of codebook (k-means) weights:** quality gains at tight storage budgets, kernel speed equal
   to INT4, and no gain when RAM binds.

### 2.5 Research gap (derived from the literature review)

| Gap | Evidence |
|---|---|
| G1: Decoder SLMs and the KV cache in MCU-class deployment | MCUBERT is encoder-only and defers the KV cache. Deeploy allocates the KV cache but does not compress it. |
| G2: Layer-wise sensitivity under hardware budgets | Deeploy uses uniform INT8. Zhu et al. note that methods depend on manual design. |
| G3: The cost of sensitivity estimation | OWQ and Shao et al. need Hessian information (Hutchinson traces), and the survey calls Hessian computation costly. |
| G4: Combining compression families | LASER (rank), Shortened LLaMA (depth) and OWQ (bits) each optimise one family. MCUBERT's NAS needs training. |
| G5: Real latency, not proxies | LUT-GEMM and Shortened LLaMA show that the speed-up depends on the kernel and the shape. Our Step 0 shows that INT4 is not faster than INT8 without a measured LUT. |

### 2.6 Section hierarchy (IEEE style, modelled on Deeploy's numbering and MCUBERT's "observations" device)

```
Abstract / Index Terms
I    Introduction                        (motivation, 3 observations, contributions, organisation)
II   Background and Related Work
     A Small Language Models and TinyStories
     B Compression of Transformer LMs (quantization, pruning, low-rank, KD)
     C Sensitivity Estimation for Mixed-Precision Allocation
     D KV-Cache Compression for Autoregressive Decoding
     E Language-Model Deployment on Microcontrollers and Edge Devices
     F Research Gap                       (+ Table I: prior-art comparison)
III  Problem Formulation
     A Decoder SLM and Notation            (Table II: notation)
     B Device Budgets: Storage, RAM, Latency
     C Motivating Observations (Step 0)
IV   SAJA Methodology
     A Overview                            (Fig. 1: pipeline)
     B Compression Option Catalogue
     C Forward-Only Sensitivity Profiling  (Eq. for S, KL)
     D Budget-Constrained ILP Allocation   (Eqs. objective + constraints; Algorithm 1)
     E Greedy End-to-End Refinement        (Algorithm 2)
     F Bounded Quantized KV Cache          (Eq. memory model)
     G Codebook (k-means) Weight Option and Table-Lookup Kernel
     H Assembly, Memory Planning and Runtime
V    Experimental Setup
     A Models and Data   B Budgets and Scenarios   C Hardware and Timing Protocol
     D Baselines         E Metrics and Statistics
VI   Results
     A Sensitivity Proxy Validation
     B Allocation Quality vs Uniform and Hessian-Based Allocation
     C KV-Cache Compression and Long Generation
     D Codebook Weights
     E On-Device Correctness, Latency and Memory (Pi 4)
     F Comparison with a TFLite / TFLite Micro Deployment
     G Ablations: Refinement, Joint vs Sequential, Depth vs Width, KD Recovery
     H Positioning Against the Base Papers (qualitative)
VII  Discussion and Limitations
VIII Conclusion and Future Work
References
```

### 2.7 Mapping: experimental results → sections

| Result source | Section | Table/Figure |
|---|---|---|
| Step 0 models, training | V-A | Table: model configurations. Fig: fig0 or fig1 |
| Step 0 budget check, RAM per KV scheme | III-C | Fig: fig5 (MCU RAM budget) |
| Step 0 latency LUT (INT4 not faster) | III-C, IV-D | Fig: fig4 |
| Step 0 parameter breakdown (MLP 51–63 %) | III-C | Fig: fig3 |
| Step 1 Spearman + cost; Step 6-A extra proxies | VI-A | Table: proxy ρ (S, local, BI, saliency, Hessian, KL, Fisher, WMSE, random); Table: cost vs #stories |
| Step 1 mean ΔPPL per option | III-C / VI-A | Table (compact) |
| Step 2 uniform / ILP / ILP+refine; Step 6-C Hessian-ILP; Step 6-F CIs | VI-B | Table: held-out PPL with 95 % CI. Fig: PPL vs storage budget (pgfplots) |
| Step 6-B multi-layer fidelity (ρ 0.67–0.78 at F12) | VI-B, VI-G | Supports the need for refinement |
| Step 3 KV schemes, window and sinks, long generation | VI-C | Table: KV schemes ΔPPL. Table or Fig: 2,048-token PPL and bytes |
| Step 6-D MCU-budget re-solve (final) | VI-C/E | Table: final MCU-budget configurations. Columns: runtime-file bytes and arena bytes (computed, as in the files), simulated PPL, Pi 4 PPL and Pi 4 ms/token. No ESP32 measurement columns. |
| Clustering Steps 0/2/5 | VI-D | Table: on − off ΔPPL with CI. Fig: fig7 |
| Step 4 file fidelity and KD | VI-E, VI-G | Table: KD (kept separate) |
| Step 5 correctness, arena, latency, ring buffer, kernels | VI-E | Table: ms/token, arena, PPL. Fig: ring-buffer latency over 1,024 tokens (pgfplots) |
| Step 5 §4 depth vs width | VI-G | Small table |
| Step 5 §5 TFLite/TFLM | VI-F | Table |
| Step 6-E joint vs sequential | VI-G | Small table plus an honest discussion |
| Step 6 Pi re-validation of re-solved files | VI-E | Rows in the final table |

### 2.8 Mapping: literature → sections

| Section | Citations |
|---|---|
| I Intro | Zhu (L1), TinyStories, Deeploy, MCUBERT |
| II-A | TinyStories, Deeploy, Raffel/T5 (L7, pre-training paradigm) |
| II-B | Zhu (L1), OWQ (L3), Shortened LLaMA (L2), LASER (L6), Rogers/BERTology (L8, head redundancy), LUT-GEMM (L4) |
| II-C | Shao (L5), OWQ (L3) [+ HAWQ-V2, Hutchinson, Wanda if D5 is approved] |
| II-D | Deeploy (KV caching) [+ StreamingLLM, KIVI, KVQuant if D5 is approved] |
| II-E | MCUBERT, Deeploy [+ TFLM if D5 is approved] |
| II-F gap | All of L1–L10 |
| IV-B/D/G | LASER (SVD option), Shortened LLaMA (block drop), BERTology (head pruning), LUT-GEMM (lookup kernel), Deeploy (constraint-programming precedent) |
| VI-G depth vs width | Shortened LLaMA |
| VI-H | MCUBERT, Deeploy, TinyStories |

### 2.9 Figure and table placement plan

- **Figures (about 6):**
  1. SAJA pipeline: a new TikZ diagram of Steps 0–5 as implemented.
  2. Decoder architecture with the compressible units marked: adapted from fig0.
  3. Motivation: latency LUT (fig4) and RAM budget (fig5), as two subfigures.
  4. Held-out PPL vs storage budget: uniform, ILP, ILP+refine and Hessian-ILP for 3 models (pgfplots, Step 2/6
     values).
  5. Long-generation PPL and KV bytes, full vs bounded cache (Step 3 values).
  6. Pi 4 ms/token over 1,024 generated tokens, showing the ring buffer (Step 5 values).
- **Tables (about 10–12):**
  - prior-art comparison;
  - notation;
  - model configurations and budgets;
  - option catalogue;
  - proxy ρ;
  - profiling cost;
  - allocation PPL with CI;
  - KV schemes;
  - final ESP32-S3 configurations;
  - clustering;
  - Pi 4 latency and memory;
  - TFLite/TFLM baseline;
  - ablations/KD.

### 2.10 Decisions I need from you before Phase 3

| # | Decision | My recommendation |
|---|---|---|
| D1 | **Format.** IEEE conference (`IEEEtran conference`, 6–8 pages) cannot hold the ~12 tables above. | **IEEE journal format** (`IEEEtran journal`, ~12–14 pages, like Deeploy). A conference version can be cut from it later. |
| D2 | **Existing draft** in `Llm_evaluation/paper/` | **Write fresh** following this blueprint. Use the old draft only to cross-check numbers and BibTeX. |
| D3 | **"Joint" framing**, given that Step 6 shows joint = sequential at the MCU budget | Title A. Keep the single ILP as the formulation, but do not claim that jointness is the source of the gain. State the Step 6 result openly. |
| D4 | **Final ESP32-S3 numbers** | The Step 6 re-solved, Pi-validated files (M7) |
| D5 | **Method-provenance citations outside the spreadsheet.** These cover methods the experiments actually use: HAWQ-V2 (Hessian baseline), Hutchinson (trace estimator), Wanda (saliency proxy), StreamingLLM (sinks), KIVI and KVQuant (per-channel keys), OR-Tools/SCIP (solver), llama2.c (export/runtime), TFLite Micro (baseline), Hinton KD, STE, Deep Compression (k-means weight sharing). | **Include them.** I will verify each entry's metadata during writing and fabricate none. Without them, the methods section would describe borrowed techniques without credit. |
| D6 | **Sensitivity proxy:** the allocation used S, but Step 6 finds KL better | Keep S as the method. Report KL as a finding and an ablation (it also appears in the clustering run R4). |
| D7 | **T5 (Raffel) and BERTology (Rogers)** are weak fits for a decoder-SLM paper | Cite each once where it genuinely supports a sentence (pre-training paradigm; head redundancy). Do not pad. |
| D8 | **Author/affiliation** | As in the existing draft, unless you change it |

### 2.11 Information that is missing (cannot be filled without new experiments)

- Energy per token on any device.
- Any ESP32-S3 latency, and any Pi 3 B+ / Cortex-A53 latency.
- Downstream task accuracy (GLUE/BoolQ/PIQA/WikiText-2) and GPT-4-style story grading.
- A direct numerical comparison with MCUBERT or Deeploy on the same hardware and model.

These will be stated as limitations and future work, not filled with assumptions.

### 2.12 Reporting rule: ESP32-S3 (binding for every section)

No ESP32-S3 board was used. The paper reports **only** what the experiment files record:

| Allowed (source) | Not allowed |
|---|---|
| The budget values F = 6,291,456 B and S = 327,680 B (`step_0/device_budgets.json`) | Any ESP32 latency, ms/token, tok/s, cycles or energy |
| Runtime-file bytes and arena bytes computed by the planner and size model (Step 4 `STEP4_RESULTS.md`, Step 5 §2, Step 6-D, Step 6 Pi re-validation table) | "Runs on", "deployed on" or "demonstrated on the ESP32-S3" |
| The fits / does-not-fit verdicts exactly as the files state them, including the failures: 3M Step 5 file 2,752 B over; clustered 8M file 28,992 B over | Estimating ESP32 speed from Pi 4 or x86 numbers |
| Simulated PPL of the allocations selected for this budget, and their Pi 4 measurements, labelled "Pi 4" | ESP-NN, flash-streaming or SRAM-bandwidth statements |
| The phrase "MCU-class budget (ESP32-S3 limits)" | The ESP32 hardware description from `device_budgets.json` (LX7 @ 240 MHz, etc.) presented as a test platform; it may appear only as the source of the budget |

The configuration name `esp32s3` in the files will be written as "the MCU-budget configuration" in the text, so
that no reader takes it for an on-board measurement.
