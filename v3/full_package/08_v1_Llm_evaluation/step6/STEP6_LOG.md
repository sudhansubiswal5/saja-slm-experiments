# Step 6 — Revision experiments, Tier 1 (reviewer risk sheet): work log

Running log of everything done for Step 6, newest entries at the bottom. Date 2026-11-11 (IST).
Scope: Tier 1 of `paper/Reviewer_Comments_Risk_Sheet.md` ("Start Tier 1", user, 2026-11-11), target venue
ESWEEK 2027 journal track (ACM TECS). Results go to `step_6/results/`.

## Tier 1 items and how each is answered

| Risk | Item | Experiment (part) |
|---|---|---|
| R6 | 3.05M runtime file 2,752 B over 6 MB | Storage model = exact runtime-file bytes (`runtime_size.py`); re-solve the MCU budget (D) |
| R6 | 1.07M: full-context INT8 cache was missing from C | Extended candidate set C (+ K8/V8 full, K8/V8 4+124, K8/V8 4+252, K4/V8 4+252) (D) |
| M1 | No error bars | Per-window NLL of every reported configuration; bootstrap 95 % CIs + paired differences (F, report) |
| R2/R3 | Weak baselines / novelty | Hessian-trace ILP (HAWQ-v3 style) on the same option space, sweeps + MCU budget (C) |
| R3 | Joint vs sequential | Weights-then-cache and cache-then-weights at the MCU budget (E) |
| R5 | Additive objective unreliable | Multi-layer fidelity: random + budgeted allocations, rho(summed proxy, PPL) (B) |
| R8 | Score circular / one competitor | KL(logits), diagonal Fisher, weight MSE, random proxies for every option (A) |
| R9 | Perplexity only | Top-1 agreement and KL to FP32 for every configuration (F) |
| E1-E3 | Template / anonymity | Done in the paper pass after the results (ACM TECS `acmsmall`, `anonymous,review`) |

## Log

### 1. Reading Steps 1-4 (inputs to Step 6)
- Read `step1_profile.py` (Profiler, option catalogue, Hessian traces), `step2_allocate.py` (Problem, ILP, refine,
  Evaluator), `step3_kv.py` (KVSim, kv_layer_bytes, step2_rerun with KVEvaluator), `step4_assemble.py`
  (load_configs, read_artifact, file_to_dense, load_dense), `step5_export.py` (runtime file layout).
- Step 3 re-solve times per KV scheme: 1M 8-10 s, 3M 28-31 s, 8M 83-193 s -> 9 schemes x 3 models fit easily.
- All Step 1 Hessian scores are positive (min 1.7e-6), so a Hessian-cost ILP needs no clipping.
- Step 4 `.saja` files (training-free + KD) exist in the step4 Kaggle output -> per-window metrics can load the exact
  weights and stored key scales behind the paper's +KV, device and KD numbers.

### 2. Exact runtime-file size model (R6)
- `step_6/runtime_size.py` (pure Python): header 256 B + 64 B/layer + 14 x 32 B buffer table + 64 B per tensor +
  every blob 64-B aligned (codes, scales, norms, key scales, INT4/INT8 key-channel index lists, RoPE tables).
- Additive per option (head option, each layer option) + fixed part; the metadata alignment adds 0 or 32 B, so the
  ILP uses the fixed part + 32 B (upper bound, <= 32 B slack).
- **Check against the 35 `.sajb` files measured in Step 5: 35/35 exact to the byte** (upper bound = +32 B on all).
- Why the Step 2 model missed it: it counts weights + scales + norms only; the runtime file also holds RoPE tables
  (cap x 16 x 8 B: 32 KB for the 1M 4+252 ring), key-channel index lists, descriptors and alignment
  (1M +40.4 KB, 3M +29.6 KB, 8M +31.0 KB over the Step 2 storage value).

### 3. Status message to the user (asked "whats taking so much time")
- Explained: no run yet; code reading + the exact size model done; next = one Kaggle script for all parts
  (~30-45 min to write), Kaggle run (~1-2 h, two T4), Pi re-validation of changed files only.

### 4. User asked "will it require pi"
- Answer: not for the Kaggle part. The Pi is needed only at the end, for ~20-30 min, if part D changes an MCU-budget
  file (expected for 3.05M, which must shrink by ~3 KB; possibly 1.07M if an INT8 cache wins), to re-measure those
  files for Table 8.

### 5. Code written (Kaggle; only syntax-checked locally, per the Kaggle-only rule)
- `step6_config.py`: inputs of Steps 0-4 via env vars; points the earlier steps' output folders to scratch space;
  extended KV candidate set (+ `n6_k8v8_full`, `n6_k8v8_s4w124`, `n6_k8v8_s4w252`, `n6_k4v8_s4w252`); fidelity and
  bootstrap settings.
- `step6_tier1.py`, parts per model (resumable, results in `<model>/step6.json`):
  - A `ProxyProfiler` (subclass of Step 1's Profiler, same options): + KL(logits), diagonal empirical Fisher
    (per-sequence gradients, 256 stories), weight MSE; checks S against Step 1.
  - B 60 budgeted allocations (ILP with log-normal noise on S at F30/F20/F15/F12) + 40 random allocations; held-out
    PPL on 128 windows; summed value of every proxy.
  - D `RTProblem` = Step 2 Problem with storage = exact runtime-file bytes; 9 KV schemes x (ILP + refinement) with the
    KV cache simulated (Step 3's procedure); selection by calibration PPL; Step 4 hand-off json + `assemble()` of
    the selected file (and the best bounded one if different).
  - C Hessian-score ILP at the sweeps (weights only) and at the MCU budget (runtime storage, selected scheme), plain
    and + our refinement.
  - E weights->cache (cache ignored, RAM unconstrained, then best fitting scheme) and cache->weights (best scheme on
    FP32 weights among those fitting with all heads, then its allocation).
  - F per-window NLL / top-1 agreement / KL to FP32 for every paper configuration (Step 2 uniform/ILP/SAJA, Step 4
    files incl. KD, first-round MCU caches, Pi config) + all new ones; `--report` = bootstrap CIs (10,000 resamples,
    paired differences), `STEP6_REPORT.md`, `ci.csv`, `paired.csv`, `proxies_spearman.csv`.
- `step6.ipynb`: same pattern as Steps 2-4 (find inputs under /kaggle/input, OR-Tools install, GPU0 = 8M,
  GPU1 = 1M then 3M, report, zip).

### 6. Kaggle
- Private dataset `sudhansubiswal5/step-6-code` created (3 files).
- Kernel `sudhansubiswal5/step6` v1 pushed (GPU T4 x2; inputs step-0, step1-step4 outputs + code datasets) -> QUEUED.
- 21:52:50 kernel left the queue -> RUNNING. Background watcher waits for COMPLETE / ERROR.

### 7. Pi side prepared (for changed MCU files only)
- `step_5/step5_pi.py`: backward-compatible env overrides `SAJA_ART`, `SAJA_SAJB`, `SAJA_RES` (separate folders, so
  Step 5 results are never overwritten) and `SAJA_ONLY` (substring filter on `<model>/<name>`); `validate` no longer
  requires a step4.json next to the artifacts. Unset variables = exactly the Step 5 behaviour.
- Caveat noted: Step 4's CompactDecoder (the NumPy reference for `validate`) asserts a sink+window INT4-key scheme and
  the Step 5 FullCacheDecoder covers only the full INT8 cache; if part D selects a bounded INT8-key scheme, the
  reference decoder needs a small extension before `validate` (ppl / bench / mem work for any scheme).

### 8. Kaggle run complete (21:52 -> 22:39 PC time; 1M+3M on GPU1 ~25 min, 8M on GPU0 ~45 min)
- 22:31 the PC lost DNS for a moment (network switch); the watcher stopped on the error, the run was unaffected;
  watcher restarted with tolerance for network errors.
- Output `step_6_results.zip` downloaded and extracted to `step_6/results/` (testzip clean): STEP6_REPORT.md, ci.csv,
  paired.csv, proxies_spearman.csv, per-model step6.json + perwin.npz, proxies/*, new .saja files
  (1M esp32s3_v6 + esp32s3_v6_bounded, 3M esp32s3_v6, 8M esp32s3_v6), logs.
- **Reproduction:** every recomputed configuration equals its reference value to 4 decimals (Step 2 weights-only,
  Step 4 files incl. KD, Step 3 MCU rows); S recomputed in part A equals Step 1 exactly (max rel. diff 0).

### 9. Results (details: results/STEP6_REPORT.md)
- **A (R8) single-option proxies vs dPPL, rho over all options:** KL(logits) 0.997/0.997/0.996 > S 0.988/0.987/0.979
  > Fisher 0.981/0.981/0.974 > block-local 0.967/0.973/0.964 ~ block influence > Hessian 0.955/0.947/0.932 > weight MSE
  0.93-0.94 > saliency 0.85-0.89 >> random ~0.0. KL costs the same forward passes as S. -> S is NOT the best
  forward-only proxy; KL is, on every family (SVD 0.98-0.99, heads 0.99, drop 0.98-1.00).
- **B (R5) multi-layer fidelity (summed proxy vs held-out PPL, 128 windows):** budgeted pool (60 allocations over
  F12-F30) rho 0.98-0.99 for S; within one budget F20 0.91-0.98, F15 0.94-0.96, F12 only 0.67-0.78; random pool
  0.80-0.94. KL summed is best or tied in most columns. -> the additive objective ranks allocations well across
  budgets but weakly among near-equal candidates at the tightest budget (where refinement helps).
- **D (R6) MCU re-solve, runtime-file storage + extended C:**
  - 1M: selected **K8/V8 full context** (val 5.5753 = FP32), best bounded **K8/V8 4+252** (5.5818); old 5.6892.
    Both keep FP32 weights; file 4,304,576 B.
  - 3M: same scheme K4/V8 4+124, allocation changes one layer (attention FP32 -> INT8): file **5,870,272 B**
    (was 6,294,208 B = 2,752 B over), val 4.2715 vs 4.2709 (paired dPPL +0.0007, CI -0.0002..+0.0015).
  - 8M: unchanged (K4/V8 4+60, 3.8476, file 6,221,120 B).
  - New INT8 schemes are much worse for 3M / 8M (head pruning needed to fit RAM).
- **C (R2/R3) Hessian-trace ILP, same option space:** ties at F30/F20 and at the MCU budget (8M 3.8471 vs 3.8476,
  n.s.; 3M 4.2705 vs 4.2715); F15 mixed (1M Hessian 7.337 vs S-ILP 7.693 / SAJA 7.332; 3M S better by 0.019);
  **loses clearly at F12** (1M 24.25 vs 16.24, 3M 10.75 vs 8.02, 8M 6.15 vs 5.18) and under **F20_T25** (8M 763.9 vs
  7.75; 3M 142.5 vs 18.7; 1M 83.2 vs 55.9). With our refinement the Hessian ILP recovers part of it (8M T25 9.34,
  3M 24.78, 1M 52.46 - the last one better than SAJA's 55.92; 1M F15 7.21 also better than SAJA 7.33).
- **E (R3) joint vs sequential:** weights->cache and cache->weights give **the same allocation and scheme as joint
  for all three models** (1M 5.5753, 3M 4.2715, 8M 3.8476). The +2.82 -> +0.28 gain of the paper comes from the
  bounded per-channel cache design (vs the full-context per-token cache), not from solving weights and cache jointly.
- **F (M1, R9):** 95 % CIs are about +-2.5 % of PPL; SAJA vs uniform significant everywhere (P = 1.0); refinement
  gains significant at 1M F20/F15/F12, 3M F12, 8M F12 and all F20_T25; KD gains all significant. Top-1 agreement
  and KL to FP32 follow the PPL ranking (e.g. 8M MCU 89.2 %, KL 0.078; KD 91.1 %, 0.058).
- **Pi needed:** yes, for the changed files 1M esp32s3_v6 (+ _bounded) and 3M esp32s3_v6. 8M unchanged.

### 10. Pi re-validation prepared (Pi not reachable at 22:45: SSH timeout to <pi-address>)
- `step5_pi.py` FullCacheDecoder generalised: INT8 keys with FP16 sinks + ring window (1M K8/V8 4+252) as well as the
  full cache; `reference_logits` uses CompactDecoder only for INT4-key windows. Step 5 behaviour unchanged.
- `step_6/step6_pi.sh`: export -> validate -> bench -> mem -> ppl (2 workers) for the new files only, in
  ~/saja/{artifacts6,sajb6,results6}. Files: 1M esp32s3_v6 (K8/V8 full), 1M esp32s3_v6_bounded (K8/V8 4+252),
  3M esp32s3_v6 (K4/V8 4+124, 5,870,272 B runtime file). 8M unchanged -> not re-run.

### 11. Pi run (user: "Pi is on")
[line removed: access details of the Raspberry Pi]
  (`netsh wlan connect name="NITD"`, PC <pi-address>); `rpi.local` gave only IPv6 link-local; ARP found the Pi's MAC
  dc-a6-32-f2-1d-b6 at **<pi-address>** (key login OK, fresh boot, 41.8 C, throttled=0x0). Update rpi_access.md /
  memory if the address stays.
- Copied the 3 new .saja files (sha256 recorded below), the updated step5_pi.py, step6_pi.sh and heat_guard6.sh
  (Step 5 heat guard pointed at the Step 6 script, log ~/saja/results6/step6_pi.log). Both started detached
  (setsid nohup) at 23:25.
  - 1M esp32s3_v6.saja          2c6ae00dc5cb3204e74daa29c4bb6660eaaa22a6d1b571b3f25bfa186d25082e
  - 1M esp32s3_v6_bounded.saja  0602d2aab9d8e4cfc054df9260f8684be9d293ff75fe1ffbb1ee5f281361dcfe
  - 3M esp32s3_v6.saja          580734583833d71e62a363d284c4fcf57c18f81836a6af417310704f3d8009ae
- export: runtime files 1M 4,304,576 B (both), 3M **5,870,272 B** = the runtime_size.py prediction exactly; arenas
  1M 288,144 B (full K8) / 291,984 B (K8 4+252), 3M 265,376 B, all < 320 KiB; planner 9.1-9.5 KB vs 18.1-19.8 naive.
- validate (1M): C runtime vs NumPy reference 100 % argmax agreement, max |dlogit| 0.017-0.020, PPL equal
  (full K8 6.9056 on 256 tokens; K8 4+252 8.7632 on 512 tokens - the generalised FullCacheDecoder works).
- User: "just open the deployment" -> the Pi monitor page. `step_5/tools/pi_monitor.py` got a Step 6 mode
  (`SAJA_MON_STEP6=1`: ~/saja/results6, stages export/validate/bench/mem/ppl, log step6_pi.log; default unchanged),
  started detached on the Pi (thermal log ~/saja/results6/thermal_log.csv) and opened at http://<pi-address>:8765 in
  the built-in browser. At 23:30: export, validate, bench (11/11), mem done; held-out PPL (6 runs, 2 workers) running,
  SoC 72.5 C, throttled=0x0. First timings: 3M esp32s3_v6 scalar 7.840 / NEON 3.874 / NEON+A8 2.794 ms/token
  (old 3M file 7.707 / 4.061 / 3.038); 1024-token ring run flat at 3.02-3.03 ms after the window fills.

### 12. Snapshot of the Pi results + private GitHub repo (2026-11-11)
- Copied from the Pi (`~/saja/results6`) to `step_6/results/pi/`: export, validate (JSON only), bench, mem and
  `step6_pi.log`. The held-out PPL phase was still running on the Pi (3M esp32s3_v6), so PPL is not in this snapshot.
- Copied the Pi-only chaining scripts from `~/saja/step_5` to `step_5/pi_scripts/` (heat_guard.sh, phase2.sh,
  phase3.sh, stop_at20.sh). The local `step5_pi.py`, `step5_export.py` and runtime sources match the Pi copies.
- Wrote the top-level `README.md` (layout, headline results per step, Pi reproduction steps, evidence limits) and
  pushed the experiment folders to a new private GitHub repo. Left out (regenerable): Pi reference-logit `.npy`
  dumps, `step_5_results.zip`, local smoke-test weights, `__pycache__`.

### 12. Pi run complete (23:25 -> 23:44)
- Copied ~/saja/results6 (no *.npy) to `step_6/results/pi/results6/`. A partial copy from 23:29 (not made by this
  log's commands; identical files, shorter log) was found at the top of `results/pi/` and moved to
  `results/pi/_snapshot_2329/`.
- Thermal: timed runs (bench 23:26-23:27) at 43-58 C, throttled=0x0 in the driver's stage lines; first non-zero flag
  23:34:54 (0x80000, 81.3 C) during the untimed PPL run; heat guard paused 4 times (82.3-82.7 C). Untimed only.

| file | runtime file B | arena B | RSS KB | scalar ms | NEON ms | NEON+A8 ms | PPL sim | PPL Pi (W / A8) |
|---|---|---|---|---|---|---|---|---|
| 1M esp32s3_v6 (K8/V8 full) | 4,304,576 | 288,144 | 6,084 | 2.536 | 1.805 | 1.805 | 5.5753 | 5.5753 / 5.5753 |
| 1M esp32s3_v6_bounded (K8/V8 4+252) | 4,304,576 | 291,984 | 6,096 | 2.545 | 1.809 | 1.800 | 5.5818 | 5.5818 / 5.5818 |
| 3M esp32s3_v6 (K4/V8 4+124) | 5,870,272 | 265,376 | 7,596 | 7.840 | 3.874 | 2.794 | 4.2715 | 4.2715 / 4.2722 |

- Validation vs NumPy reference: 1M both files 100 % argmax, max |dlogit| 0.017-0.020; 3M W-only 100 % / 99.8 %
  (scalar), max |dlogit| 0.21 (INT4 key rounding flips, as in Step 5); A8 99.0 %.
- 1024-token ring: 1M bounded 1.48 -> 2.25 ms by token 256, flat 2.25-2.27 after; 3M 2.28 -> 3.02-3.03 flat.
- All 3 new files: runtime file <= 6 MiB and arena < 320 KiB; on-device PPL = simulated PPL (W-only exact).

### 13. Status
Tier 1 experiments complete (Kaggle + Pi). Paper not changed yet: the findings in section 9 (KL > S, joint =
sequential, Hessian ties at mild budgets) need the user's decision on framing before the paper pass.

### 14. Pi results pushed to the private repo
- Removed a second copy of the finished run that I had pulled to the top of `results/pi/` (ppl.json and step6_pi.log
  identical to `results6/`; its thermal log only had extra idle samples after the run). `results6/` is the
  complete run.
- README: added the Pi re-validation table, pointed the raw-results table at `results/pi/results6/` and dropped the
  "PPL still running" note. Pushed `step_6/results/pi/` + this log + README. `step6_tier1.py` / `step6_kl.py`
  (the KL switch, still in progress) were left out of the commit.

### 14. Decision: "Switch to KL" (user)
- The method's sensitivity score becomes S(l, o) = KL(p_FP32 || p_option) (forward-only, same passes as before).
- User asked "have u made changes in paper": no - the paper is unchanged since the Step 5 approval; one paper pass
  after the KL results (numbers, CIs, new baselines, honest joint-vs-sequential framing, TECS anonymous template),
  shown for approval before Overleaf.
- `step6_tier1.py`: backward-compatible switches `BOUNDED_ONLY` (selection among bounded caches), `part_mcu(...,
  assemble=False)` (hand-off only), `part_hessian(..., sweeps=False)` (MCU budget only).
- `step6_kl.py` (new): K1 Step 1 profile with S := KL (KLProfiler = Step 1 Profiler with out_err := KL, so the
  head order follows KL; true dPPL + Hessian for every option; KL from 8/16/32/64 stories), K2 Step 2 run_model
  unchanged on the KL table, K3 MCU re-solve (runtime storage, extended set, bounded selection) + Hessian ILP at the
  selected scheme + joint vs sequential, K4 Step 4 run_model unchanged (assembly + KD), K5 per-window stats;
  report with paired KL-vs-S bootstrap against the first Tier 1 run's perwin.npz.
- Policy for the MCU budget in the KL run: **bounded caches only** (constant RAM for any length); the full-context
  INT8 result for 1M is still reported (it remains in the candidate records).
- Dataset `step-6-code` new version; kernel `sudhansubiswal5/step6kl` v1 pushed -> RUNNING immediately.
- 2026-11-12, user: **"no use of pi"** -> no further Pi runs. If a KL file used in Table 8 / 9 changes, report its
  runtime-file bytes and arena as computed (exact: runtime_size.py / planner, 38/38 checks), its PPL as simulated
  (labelled), and no latency; Table 8 keeps measured rows only for unchanged files.

### 15. Paper pass started while the KL run is going (user: "keep posted and write paper")
- methodology.tex: Eq. (score) = KL(softmax(y) || softmax(y^(l,o))); resource model = exact runtime-file bytes for
  device budgets (fixed part moved into F); candidate set C = bounded caches (K4/V4, K4/V8 x W 60/124/252; K8/V8 x
  W 124/252), full-context cache reported only for comparison.
- main.tex: ACM TECS template `acmsmall,review,anonymous`, `\acmJournal{TECS}`, CCS concepts (\ccsdesc).
- references.bib: + yao2021hawqv3 (verified: arXiv 2011.10680 + PMLR 139:11875-11886); related_work.tex and Table 1
  updated (HAWQ-V3 = ILP with size/latency budgets, bit-widths only). New reference awaits the user's approval.
- Experiments / abstract / intro / conclusion numbers wait for the KL run. Nothing synced to Overleaf yet.

### 16. KL run complete (Kaggle step6kl, finished 01:00) - results in results_kl/STEP6KL_REPORT.md
- Single-option fidelity with KL: rho 0.998 / 0.997 / 0.997 (S 0.988 / 0.988 / 0.981, Hessian 0.960 / 0.945 / 0.932);
  8 stories: rho 0.998 / 0.995 / 0.992 at 0.11-0.14x the Hessian time.
- Sweeps (weights only), KL vs S SAJA: 1M F15 7.227 vs 7.332 (better), 3M F15 4.758 vs 4.773 (better),
  8M F12 5.097 vs 5.185 (better), 3M F20_T25 16.95 vs 18.71 (better); worse: 3M F12 8.054 vs 8.019,
  8M F20_T25 8.033 vs 7.748. Others equal.
- MCU (bounded selection): 1M K8/V8 4+252 5.5818; 3M K4/V8 4+124 4.2705 (5,870,272 B, same file as the Pi-measured one?
  allocation differs slightly - check); **8M: calibration PPL picked K4/V4 4+124 (calib 4.0920 vs 4.0941) but held-out
  4.0853 vs 3.8458 for K4/V8 4+60** -> selection by calibration PPL fails for 8M under KL; weights->cache (3.8458) beats
  joint by +0.24 (significant). Needs a decision before the paper pass (e.g. tie-break / larger calibration set,
  or report as a limitation).
- Hessian ILP at MCU: 8M 4.2645 (worse than SAJA 4.0853), 1M/3M tie.
- NEXT (not done): decide the 8M MCU selection issue; then write experiments/abstract/intro/conclusion with KL numbers;
  compile; show for approval; sync Overleaf.

### 17. Paper updated with the KL results (user: "update the results"), local files only
- Policy kept: selection by calibration PPL as the method defines it; the 7.75M near-tie (K4/V4 4+124 selected, 4.085;
  runner-up K4/V8 4+60, 3.846) is reported, not fixed with held-out data.
- experiments.tex: 4.1 baselines + statistics (Hessian ILP, sequential, bootstrap CIs, top-1/KL); 4.2 Table 4 =
  KL / relative logit error / Hessian on the KL option set + other proxies + multi-layer fidelity; 4.3 Table 5 with a
  Hessian column and KL numbers, KL-vs-S comparison; 4.4 Table 6 (first round INT8/INT4, SAJA, runner-up / full
  context), selection near-tie, joint vs sequential paragraph, packed files and latency budget with KL files;
  4.5 Table 8 MCU rows = Step 6 measured files (1M K8/V8 4+252, 3M re-solved), caption states which rows are
  first-round (S) allocations, memory paragraph (2,752 B overrun fixed), 38 files; Table 9 caption note;
  ablation: KL calibration table, refinement (8 of 24 improved, 7 of 27 re-solves), KD table with KL files.
- abstract.tex v6 (KL score, 3 key results, honest MCU / sequential sentence), introduction (method paragraph,
  contributions, Table 1 "Forward output KL"), conclusion (results + limitations: joint = sequential, selection
  near-tie, weak fidelity for near-equal allocations, unmeasured KL files).
- check_tex: all citations / labels resolve. Not compiled yet (Overleaf not touched); waits for the user's approval.

### 18. Overleaf synced and compiled (user: "Sync and compile")
- All 8 files patched in Overleaf (pairs + marker splices), each verified equal to local (length + hash).
- First compile: 0 errors, 22 pages, 3 overfull boxes from the single-column layout (intro figure 10.4 pt, Table 1
  3.9 pt, Table 8 4.2 pt) -> figure widths 0.46\columnwidth, Table 1 p-columns widened, Table 8 tabcolsep 3.5 pt.
- Final compile: 0 errors, 0 overfull, no undefined references, 21 pages. Zip and 03_final_validation.md refreshed.
- 2026-11-12: user approved the revision ("Approve revision"), including the new HAWQ-V3 reference.

### 19. 7-page IEEE version (user: "reduce the paper to 7 pages cut the related work introduction", "use ieee format")
- Format question unanswered -> default: IEEE conference (IEEEtran, two-column), anonymous, 7 pages + references.
- Backup of the approved 21-page TECS version: paper/archive/tecs_21p_2026-11-12/.
- Rewritten (local): main.tex (IEEEtran, IEEEtran bib style, hidden camera-ready author block), abstract (IEEEkeywords),
  introduction (2 paragraphs + 3 contributions; Fig. 1 and Table 1 removed), related work (2 paragraphs), methodology
  (observations + overview merged, Eq. score/Hessian/ILP/kvbytes kept, figure/notation/key-quant eq removed),
  experiments (Tables fidelity/storage/device/hw kept; calibration, long-generation, TinyML, KV ablation, KD and
  depth/width tables folded into sentences), conclusion (one paragraph). All numbers unchanged from the approved
  revision. check: all citations/labels resolve, all 22 bib entries cited.
- Overleaf sync blocked: the built-in browser was signed out of Overleaf (login page); waiting for the user to sign in.
  Not compiled yet, so the page count is not verified.
- User signed in to Overleaf in the built-in pane. All files synced (hash-verified). First IEEE compile: 5 pages,
  4 overfull boxes (score and ILP equations, Tables device/hw) -> equations reflowed, both tables made full-width;
  overview figure (tikz), TFLite comparison table and distillation table restored to use the space.
- Final: 0 errors, 0 overfull, no undefined references, **6 pages** (within the 7-page limit). Zip and
  03_final_validation.md refreshed.
- 2026-11-12: user approved the 6-page IEEE version.
- 2026-11-12: followed templateieee.pdf (IEEEtran bare_conf demo): author block shown, \IEEEpeerreviewmaketitle, keywords commented out, Acknowledgment ('free GPU resources of Kaggle'). Overleaf synced (hash-verified), 0 errors / 0 overfull / 6 pages.
