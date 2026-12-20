# Second dataset (WikiText-2): plan, checks and pass rules

Written 2026-12-16, **before any code and before any WikiText-2 number was seen**. Status: approved by Sudhansu on 2026-12-16 (no edge-device runs). The verdicts at the end
are filled in only from outputs, and the rules are not changed after the run.

## Question

Every SAJA result so far uses TinyStories: training, calibration, distillation and test. This plan covers two open items of the v3 text:

- **R1 (second dataset):** do SAJA's gains over uniform quantization also hold on real text?
- **M7 (out-of-domain calibration):** does the sensitivity score still rank the options well when it is computed on other text?

**What to expect.** The 1M / 3M / 8M models have only seen children's stories. Their PPL on Wikipedia text will be high for every file,
FP32 included. So the result is the *difference* between SAJA and uniform files, not the PPL itself. The numbers cannot be compared with
WikiText-2 PPLs in other papers, because the tokenizer (2,048 tokens) and the training data differ.

## Data

| Item | Value |
|---|---|
| Source | `Salesforce/wikitext`, config `wikitext-2-raw-v1`, revision `b08601e04326c79dfdd32d625aee71d232d685c3` (CC BY-SA 3.0, GFDL) |
| Test split (4,358 rows, 1.31 MB) | PPL. Used for nothing else |
| Train split (36,718 rows, 11.06 MB) | Part B calibration text; unigram reference |
| Validation split (3,760 rows) | Smoke test of the code only |
| Text | As published: no cleaning, no lower-casing |
| Articles | A new article starts at a level-1 heading (` = Title = `). Each article is BOS + tokens, as each story is in Step 0 |
| Tokenizer | Step 0's 2,048-token tokenizer, unchanged. It has byte fallback, so no character is lost |
| Windows | Step 0's rule: 256 tokens, no overlap, the whole test split. The number of windows is written down before any PPL is computed |

## Part A: the existing files on WikiText-2 (no new allocation, no training)

| Group | Files | Compared with |
|---|---|---|
| FP32 | 3 models | - |
| Step 2 v3 allocations, refined (`off`, `on`) | F20, F15, F12 | best uniform, uniform k16 / k8, each other |
| Step 4 v3 files with their KV schemes | the 52 files: training-free, distilled (seed 0), clustered | FP32, each other |

**Best uniform setting** = the one with the lowest recorded TinyStories PPL in the same option space and budget. It is fixed in advance, not
chosen on WikiText-2.

Measured for every file: PPL, mean NLL per token, **KL to the FP32 model** and top-1 agreement with it. KL and agreement show how well a
file keeps the behaviour of its own FP32 model. They stay meaningful when the PPL is high.

## Part B: calibration on WikiText-2 (M7)

1. Step 1's score S = KL again for every option of the 3 models, on WikiText-2 **train** text instead of stories. Same code, same number
   and length of passages as `step1v3`, drawn with seed 0, each from a different article.
2. Step 2 again with that score, `off` at F20 and F15. The refinement also uses the WikiText-2 passages.
3. Both allocations (story calibration, WikiText-2 calibration) are tested on TinyStories (512 windows) and on WikiText-2 test.

Part B runs only after Part A has passed its checks.

## Checks (must hold before any claim is read)

| # | Check | Pass rule |
|---|---|---|
| C1 | Data | revision as above; row counts 4,358 / 36,718 / 3,760; SHA-256 of the files recorded |
| C2 | Tokenizer | decoding the tokens gives back the text of every test article; the share of byte tokens is reported |
| C3 | Separation | no Part B passage comes from an article whose title is in the test split, and none shares 64 consecutive tokens with it |
| C4 | Same files as before | every file is first evaluated on the 512 TinyStories windows: equal to its recorded PPL, \|ΔPPL\| <= 1e-4 |
| C5 | Part B code | with the story calibration set it reproduces `step1v3` S (relative difference <= 1e-4) and the recorded `off` allocations |
| C6 | Budget | every Part B allocation is within its storage budget |
| C7 | Audit | an independent script recomputes every PPL, CI and verdict from the stored per-window values |

**Is the PPL informative?** A unigram model is fitted on the WikiText-2 train tokens (add-one smoothing). If an FP32 model is not better than
this unigram on the test split, the text must say that the model does not model this text. Its PPL claims (W1, W3, W4) are then marked "not
informative", and only its KL results (W2) are read.

## Claims under test

Paired bootstrap, 1,000 resamples, seed 0, 95 % CI. Windows of one article are related, so it is done twice: over windows, as in the other
steps, and **over whole articles**. "CI below 0" means both. Differences are also given as NLL per token, which can be compared between the
two datasets.

| # | Claim | Supported if | Otherwise |
|---|---|---|---|
| W1 | SAJA has lower WikiText-2 PPL than the best uniform setting at the same storage budget, as on TinyStories | CI below 0 in all 12 cases (`off` and `on`, F20 and F15, 3 models). On TinyStories all 12 are below 0 | **corrected** with the number of cases that hold if at least 9 do and none is above 0; else **rejected** |
| W2 | SAJA stays closer to its FP32 model than the best uniform setting | KL difference: CI below 0 in the same 12 cases | as W1 |
| W3 | Weight clustering (k16 / k8) also lowers PPL on WikiText-2 at F15 and F12 | `on` - `off`: CI below 0 in all 6 cases, as on TinyStories | **corrected** with the count if none is above 0; else **rejected** |
| W4 | Distillation, done on stories, also lowers WikiText-2 PPL | distilled - training-free: CI below 0 at F15 and F12 on all 3 models | **corrected** with the cases; if a CI is above 0, the text must say that distillation costs quality outside its domain |
| W5 | The bounded KV cache costs little on WikiText-2 | descriptive: PPL with the KV scheme minus PPL with the FP32 cache, next to the TinyStories values | - |
| W6 | The score does not depend on the calibration domain | Spearman ρ between the two scores over all options > 0.8 on each model (Step 1's threshold), and ρ of the WikiText-2 score with the recorded true ΔPPL > 0.8 on each model | **corrected** with the measured ρ |
| W7 | SAJA calibrated on WikiText-2 still beats uniform on TinyStories | CI below 0 at F20 and F15 on all 3 models; the PPL change against story calibration is reported | **corrected** / **rejected** as W1 |

## How it is run

1. Code and a smoke test on Kaggle CPU (1M model, validation split).
2. Part A on Kaggle GPU in a new notebook, `wikitext2`. It trains nothing. Then the audit.
3. Part B on Kaggle GPU, only if C1-C4 hold. Then the audit.

The GPU time is measured in the smoke test and reported before Part A starts. Nothing runs on the Pi, and the Step 5 run is not affected.
Results go to `wikitext2/results/`. No existing result, paper text or methodology document is changed without asking.

## Not tested

- Models **trained** on WikiText-2, and public checkpoints (stories15M / 42M / 110M). Both are separate parts of R1.
- WikiText-2 on the Pi. The runtime was already checked against the simulation on TinyStories.
- Distillation on WikiText-2, and task datasets (GLUE, BoolQ, PIQA).

## Verdicts

Run on Google Colab (Tesla T4, TensorFlow 2.21.0) on 2026-12-16; Part A 28 min, Part B about 22 min. Values from `results/report/`.

| # | Result |
|---|---|
| C1-C3 | hold |
| C4 | holds: 123 TinyStories PPLs equal the recorded ones, largest difference 6.2e-7; 52 files |
| C5 | holds: scores equal to 2.4e-8, all 6 story-calibrated allocations equal the recorded ones |
| C6 | holds |
| C7 | audit `audit_wikitext2.py`: 1,845 checks, 2 messages, both about one borderline interval (below) |
| Informative? | Unigram PPL 303.4. FP32 PPL: **1M 402.5 (worse than the unigram: not informative)**, 3M 253.6, 8M 189.6. All three are very poor on this text |
| **W1** | **corrected: 11 of 12 cases.** Not shown: 3M `on` F15, -1.35 PPL, window CI [-1.85, -0.83], article CI [-2.73, +0.08]. On the two informative models 7 of 8 cases hold |
| **W2** | **supported**, 12 of 12 |
| **W3** | **supported**, 6 of 6 (4 of 4 on the informative models) |
| **W4** | **supported**, 6 of 6 (4 of 4 on the informative models). Outside the rule: at F20 on 8M distillation **raises** WikiText-2 PPL by 1.46 (article CI [+0.17, +2.89]) |
| **W5** | descriptive. Change in PPL in percent, KV scheme against the FP32 cache: 1M -0.1 to +0.02; 3M and 8M with the MCU schemes +0.5 to +3.5, and +10.8 to +11.3 for the 8M clustered files (64-token cache `n3_k4v8_s4w60`; TinyStories +5.5 to +5.7) |
| **W6** | **supported.** rho between the two scores 0.962 / 0.924 / 0.912; rho of the WikiText-2 score with the recorded dPPL 0.960 / 0.920 / 0.913 (story score: 0.998 / 0.998 / 0.997) |
| **W7** | **rejected.** 5 of 6 cases hold, but at F20 on 1M SAJA calibrated on WikiText-2 is worse than uniform INT4 on TinyStories: 6.502 against 6.299, +0.202 [+0.179, +0.225] |

W7 in full: against story calibration, WikiText-2 calibration changes the TinyStories PPL by +0.512 / +0.117 (1M, F20 / F15), +0.066 / +0.127 (3M) and +0.002 / +0.044 (8M).

**The borderline interval.** The upper article limit of 3M `on` F15 is +0.08 with the report's 1,000 draws and -0.05 with the audit's. With 200,000 draws (4 seeds) it is
-0.03. The verdict was fixed for the report's draws, so it stays at 11 of 12.
