# Clustering changes, prompt 3: validate the Step 2 clustering result before Step 4

Copy everything below the line into a new session, or use it as the spec for this step.
- **Earlier prompts:** prompt 1 (Step 1) is `clusturing_changes_prompt_1.md`; prompt 2 (Step 2) is
  `step_2/clusturing_changes_prompt_2.md`.
- **Scope:** validation only. Step 4 (a clustered `.saja` format) is decided from these results.

---

## Context

I am building **SAJA**: sensitivity-aware joint compression of decoder small language models for edge budgets, in
`C:\Users\sudha\Desktop\Llm_evaluation`. Every step has its own folder (`step_0/` … `step_6/`) with code, a Kaggle
notebook and a `results/` folder.

- **Base models:** self-trained Llama-style TinyStories 1M / 3M / 8M (llama2.c `.bin` in `step_0/results/models/`).
- **Step 2 with clustering** (`step_2/STEP2_CLUSTER_PLAN.md`; results in
  `step_2/results/clustering/STEP2_CLUSTER_RESULTS.md`; Kaggle `step2cluster` v1; commit `47cd9ca`):
  - **Options:** `ak16`/`ak8` (attention, all heads), `mk16`/`mk8` (MLP, full rank) and head `k16`/`k8`, using the
    exact Step 1 codebooks.
  - **Runs:**
    - R0 / R1: off / on, fp32 scales, gcc LUT, S;
    - R2: fp16 scales;
    - R3: zig cc LUT;
    - R4: KL score.
  - **Results:**
    - **Tight budgets:** lower held-out PPL at F15 / F12 on all models, with CIs < 0 (8M F12 5.19 → 3.90; 3M F15
      4.77 → 4.46).
    - **No gain:** at F30, on the Pi budget, or on the MCU budget (RAM / KV binds).
    - **Format used:** mostly MLP k16.
    - **fp16 scales:** the gain shrinks 5–22× at F15 (lost for 8M) and survives at F12.
    - **zig cc LUT:** no latency-scenario gain.
    - **Additivity:** ρ is about 0.97 with and without clustering.
- **Open issues this prompt must close:**
  1. **8M `esp32s3_kv4` is +0.47 PPL worse with clustering.** The ILP solutions are equal (−0.0009, CI includes 0).
     The R0 refinement escaped in 2 rounds; R1's stopped after 1, because the larger option space changed the K-best
     candidates. This is a search failure, not the option.
  2. **All PPLs and CIs use the same 512 held-out windows** (Step 1's). Selection never sees them, but the gains have
     not been checked on other data.
  3. **Fairness of the baseline:** INT3 / INT4 with fp32 scales overstates the clustering gain. The fp16-scale
     comparison (R2) is the fair one.
  4. **Step 3 interaction (inferred, not tested):** at the MCU budget with Step 3's bounded KV cache, 8M sits at
     about F20 (6 MiB = 20.3 % of FP32), where Step 2 measured only −0.010 PPL. 1M / 3M have spare storage. So
     clustering should not change Step 3, but this was never run with the KV simulation.

### Inputs that already exist

| What | Where |
|---|---|
| Step 2 code with clustering (`--runs R0..R4`, `--additivity`, `--cluster-report`) | `step_2/step2_allocate.py`, `step2_config.py` |
| Run results and per-window NLL (512 windows) | `step_2/results/clustering/<run>/<model>/{<scenario>.json, window_nll.npz}` |
| LUTs (gcc published, gcc rerun, zig cc) | `step_2/results/clustering/lut/` |
| Codebooks | `step_1/results/clustering/<model>/codebooks.npz` |
| Step 0 validation stream (6,400 windows used in Step 0) | `step_0/results/data/val.bin` (Kaggle "step 0" output) |
| Step 3 KV simulation + Step 2 re-solve at the MCU budget | `step_3/step3_kv.py` (`step2_rerun`, `KVSim`, `KVEvaluator`); `step_3/results/<model>/kv_for_step4_esp32s3.json` |
| Audit scripts (pure Python) | `step_2/results/clustering/audit/` |

## Goal

Decide with evidence:
- whether the clustering gain is real on data not used before;
- whether it holds against the fair (fp16-scale) baseline;
- whether it survives a refinement that cannot do worse than the no-clustering run;
- whether Step 3 needs any change.

End with a go / no-go for a clustered format in Step 4.

## Rules I want followed

- **Write first:** start with `step_2/STEP2_CLUSTER_VALIDATION_PLAN.md` (changes, experiments, claims with pass
  rules). Only then change code.
- **Experiment, then claim:**
  - No result without a measurement.
  - Use paired bootstrap 95 % CIs over windows (1,000 resamples, seed 0) for every PPL difference.
  - Write "supported / corrected / rejected" next to each claim.
- **Kaggle only for TensorFlow work:**
  - Name the notebook `step2clusterval`, with essential imports only.
  - Use the Kaggle CLI as before:
    - code datasets `step-2-code`, `step-0-code`, and `step-3-code`;
    - kernel sources `sudhansubiswal5/step-0`, `step1`, `step1cluster`, `step2`, `step2cluster`, `step3`.
  - If the batch run is stuck in "Queued", run it interactively in the browser editor and Quick Save with
    "Save output for this version".
- **Locally:** syntax checks and checks that need no NumPy / TF. This PC has no NumPy.
- **No Raspberry Pi runs.** Latency is the LUT sum only; always name the compiler.
- **Log everything** in `step_2/STEP2_LOG.md`, and in `step_3/STEP3_LOG.md` (create it if missing) for the Step 3
  part.
- **Do not overwrite published results.**
  - New Step 2 outputs go to `step_2/results/clustering_validation/`.
  - New Step 3 outputs go to `step_3/results/clustering/`.
- **Keep the default behaviour** of `step2_allocate.py` / `step3_kv.py` unchanged (Steps 3, 4 and 6 import them).
  Re-run the pure-Python audit and the R0-reproduction check after the code change.

## Changes

1. **Refinement that cannot lose to the smaller space** (`step2_allocate.py`, opt-in flag `--refine-both`):
   - when clustering is on, also refine from the clustering-off ILP solution (a member of the larger space);
   - keep the result with the lower **calibration** PPL;
   - record both paths.
   - The published refinement stays the default.
2. **Second held-out set** (`--eval-set step0_rest`):
   - Step 0 validation windows that do not overlap Step 1's 512 windows: windows 512 … 6,399 of `val.bin`,
     256 tokens each.
   - Before using them, assert they are disjoint from `eval_windows.npz`.
   - Save the per-window NLL.
3. **Re-evaluation mode** (`--reeval <run dir>`): evaluate stored allocations (by option names) on a chosen
   evaluation set without re-solving. This is used for issue 2.
4. **Step 3 with clustering** (`step3_kv.py`, opt-in):
   - pass `cluster=True` into the Step 2 re-solve at the MCU budget;
   - everything else exactly as published (KV schemes, KV simulation, selection by calibration PPL);
   - outputs to `step_3/results/clustering/`.

## Experiments and claims

**Checks first:**

| # | Check | Pass rule |
|---|---|---|
| V-K1 | With the default settings, the code still reproduces R0 (and the published Step 2) on all scenarios | same allocations, \|ΔPPL\| ≤ 1e-4 |
| V-K2 | The second evaluation set is disjoint from the 512 windows | assert passes; report the window and token counts |
| V-K3 | The Step 3 re-solve without clustering reproduces `kv_for_step4_esp32s3.json` | same scheme, allocation and PPL (\|Δ\| ≤ 1e-4) |
| V-K4 | Every allocation meets F, S and T | as in Step 2 K5 |
| V-K5 | The pure-Python audit (`results/clustering/audit/`) passes on the new outputs | no problems |

**Claims:**

| # | Claim | Experiment | Supported if | Otherwise |
|---|---|---|---|---|
| V1 | With `--refine-both`, clustering is never worse than no clustering | R1 and R2on re-run with `--refine-both`, all scenarios, vs R0 / R2off | No scenario has a CI of PPL(on) − PPL(off) above 0 | Corrected: list where and why |
| V2 | The F15 / F12 gains replicate on unseen windows | `--reeval` R0 / R1 / R2off / R2on (refine-both) F15 / F12 / F20 allocations on the second set | CI < 0 at F12 on all 3 models with **fp16 scales** (R2on − R2off), and the sign agrees with the 512-window result in every case | Corrected with the cases that flip or lose significance |
| V3 | The gain is not only "fp32 scales are expensive" | V2 on the R2 pair, plus the share of the R1 − R0 gain left in R2on − R2off | Report it as a measured fraction; supported if the fp16 gain at F12 is ≥ 25 % of the fp32 gain on ≥ 2 models | Corrected with the fractions |
| V4 | Step 3 needs no change | Step 3 re-solve at the MCU budget with clustering on, per model, with the published KV candidate set | \|PPL(on) − PPL(off)\| ≤ 0.02 and its CI includes 0, or the selected allocation contains no clustered unit, on all 3 models | Corrected: Step 3 adopts clustering for the models where the CI is < 0 |
| V5 | The refinement fix changes nothing where it was not needed | `--refine-both` vs the published refinement in R1, all scenarios except 8M esp32s3_kv4 | Identical allocations, or a CI of the difference that includes 0 | Corrected with the scenarios that change |

## Decision rule for Step 4 (state it in the report)

- **Go:** a clustered format in the Step 4 `.saja` writer, MLP k16 first, needed only for storage-sweep artifacts
  (F15 / F12), if V1, V2 and V3 are supported.
- **MCU artifact:** if V4 is supported, it stays as it is (no clustering).
- **Otherwise:** no-go; clustering stays a Step 2 result only.

## Report

Write `step_2/results/clustering_validation/STEP2_CLUSTER_VALIDATION.md` and
`step_3/results/clustering/STEP3_CLUSTER_RESULTS.md` with:
- the check table (V-K1 … V-K5);
- per model and scenario: PPL on both evaluation sets with CIs, the paired differences with CIs, and which units are
  clustered;
- the refinement paths (`--refine-both`): which start won, and the calibration and held-out PPL;
- for Step 3: the selected KV scheme, allocation, storage, RAM and PPL with and without clustering;
- every claim with a verdict, and every number traceable to a results file (re-run the audit scripts);
- the Step 4 go / no-go, using the decision rule above.

## Done when

- [ ] `step_2/STEP2_CLUSTER_VALIDATION_PLAN.md` written before any code change.
- [ ] V-K1 … V-K5 pass, or a failed check is reported and the run stopped.
- [ ] V1 … V5 have verdicts; every number is traceable to a results file.
- [ ] Nothing published is overwritten; the logs are complete; committed on `experiments` and pushed to `saja` when I
  approve.
- [ ] A short closing summary for me:
  - whether the clustering gain is real on new data and against fp16 scales, and how big it is;
  - whether the refinement fix removes the 8M loss;
  - whether Step 3 changes;
  - the Step 4 go / no-go;
  - what is still untested.
