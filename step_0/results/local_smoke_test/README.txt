LOCAL SMOKE TEST - NOT THE FINAL STEP 0 MODELS
Run on this PC (CPU, TensorFlow 2.16.2) on 2026-11-10 to check the pipeline end to end:
  data   : 19,000 stories from TinyStories-valid.txt used as "train", 2,990 as "val"
  model  : tinystories-1m trained for only 100 steps (loss 7.64 -> 4.76)
  checks : run.c tokenizer port = SentencePiece on 200/200 stories,
           exported llama2.c .bin = TensorFlow logits (max diff 2.4e-6, argmax 100 %)
The real base models come from the Kaggle notebook (step0_kaggle.ipynb).
