# WikiText-2: log

## 2026-12-16: details fixed before any WikiText-2 number was computed

The plan (`WIKITEXT2_PLAN.md`) was approved by Sudhansu. These points were open in it and are fixed here, before the first run:

1. **Articles and targets.** Window i predicts tokens 256 i + 1 ... 256 i + 256. A predicted token belongs to the article it lies in; the BOS
   token belongs to the article it starts. Bootstrap over articles: articles are resampled, PPL = exp(sum of NLL / number of tokens).
2. **Part B passages.** 256 articles of at least 256 tokens, drawn with seed 0 from the train articles whose title is not in the test split.
   Passage i = BOS + the start of the article, cut to the length of calibration story i. So the number of passages, their lengths and the
   position of BOS are those of the story calibration set.
3. **Best uniform setting.** Per model, option space and budget: the uniform entry of the Step 2 v3 result file with the lowest recorded PPL
   on the 512 TinyStories windows (`off`: INT8 / INT4 / INT3; `on`: also k16 / k8).
4. **W6, "all options".** All rows of the Step 1 v3 table. The rows `heads{h}` remove the least sensitive heads, so the two scores may remove
   different heads. The correlation without the rows whose removed heads differ is reported next to it.
5. **KL and agreement** are measured against the FP32 model with the FP32 cache, also for files with a KV scheme.

## 2026-12-16: Kaggle runs stuck in the queue, notebook rewritten (no WikiText-2 number exists yet)

- First version: three notebooks (CPU smoke test, Part A, Part B) and a code dataset. `wikitext2cpu` pushed at 12:43 IST, the same test on a
  GPU machine (`wikitext2smoke`) at 14:01. Both stayed QUEUED; neither ever started. GPU quota 30 of 30 h free.
- A one-line CPU script (`wikitext2-queue-test`) was also QUEUED, so the WikiText-2 code did not cause the wait. `gate-teacher`
  (another project, 10 December) also reports QUEUED.
- The same happened before: `step1v3` v1 (over 3 h) and `step2v3` v1 (41 min). Both ran after v1 was cancelled and v2 pushed. `step4v3` waited
  75 min, then ran without a change.
- Sudhansu: stop the Kaggle runs and rewrite the code. The Pi run is left to finish.
- Rewritten as **one** GPU notebook, `wikitext2`: it queues once, the code is inside the notebook (no code dataset), and it uses the machine
  image that `step4v3` ran with. It stops if the smoke test fails, and Part B starts only if C1-C4 hold.
- Difference from the plan: the smoke test runs on the GPU machine instead of a CPU machine, and the independent audit (C7) covers both parts
  after the run instead of sitting between them. Measures, checks and pass rules are unchanged.
- 18:41 IST: with Sudhansu's OK, `wikitext2cpu`, `wikitext2smoke` and `wikitext2-queue-test` were deleted on Kaggle (all still QUEUED, no outputs).
  The rewritten notebook `wikitext2` v1 was pushed (T4, private): QUEUED at 18:42.
- 19:29 IST: Kaggle `wikitext2` v1 still QUEUED. Sudhansu: "gpu and tpu both are busy can we ue colab".
- **Colab version** (`make_wikitext2_colab.py` -> `colab/`): the same run code, stages, checks and pass rules. Differences: inputs from a zip in Google
  Drive, results saved to Drive after each model, finished models skipped after a disconnect, one T4 instead of two, and Colab's own package versions
  (TensorFlow version recorded in every result file). C4 and C5 compare with the recorded Kaggle numbers, so they also test the new machine.
- Dry run on this PC: unpacking and setup work, all 52 model files in the zip have the recorded sha256. The TensorFlow part has not been run yet.
- **Rule set before any result:** if both Kaggle and Colab finish, the reported run is the one that finished first with C1-C6 holding; the other
  one is kept as a repeat.

### Colab run (2026-12-16, started through Sudhansu's signed-in Chrome on their request "upload it take access")
- Drive folder `wikitext2_colab`: the input zip in 25 pieces (browser limit 10 MB per upload; the notebook joins them and checks the sha256) and the notebook.
- **Two fixes before any result was used:** `/kaggle/input` is read-only on Colab, so inputs go to `/content/w2_input`; `part_a` used the variable `R` before it
  was assigned (`wikitext2_run.py`). The Kaggle run `wikitext2` v1 in the queue still has the second bug and would stop in its smoke test.
- Machine: Tesla T4, TensorFlow 2.21.0, Keras 3.15.1, NumPy 2.4.6, OR-Tools 9.15.6755.
- C1, C2, C3 hold. Unigram PPL: test 303.39, validation 302.89. Test split: 62 articles, 570,093 tokens, 2,226 windows.
- Smoke test (1M, 64 **validation** windows, Part A and Part B): passed; TinyStories PPL equals the recorded values to 3.7e-8.
- **Colab run COMPLETE** (20:42 IST). `wikitext2_results.zip` (11,792,785 B) unpacked to `results/run/`; `wikitext2_report.py` -> `results/report/`.
- Audit: 1,845 checks, 2 messages, both from the same borderline interval (W1, 3M `on` F15). Checked with 200,000 draws: upper article limit -0.03. The report's
  verdict (11 of 12) is kept, because the draws and the rule were fixed before the run.
- Verdicts are in the plan. W1 corrected, W2, W3, W4, W6 supported, W7 rejected; 1M is not informative (worse than a unigram). No docx or paper text was changed.
