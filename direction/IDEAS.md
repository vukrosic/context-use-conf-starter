# Open questions

Each one runs on a laptop CPU in minutes. Commands start from the pack root; add `--out runs/mine.jsonl` and read the result with `python3 analysis/context_used.py` (point it at your file by copying rows into `runs/main.jsonl`).

1. **Does context used grow with training past 800 steps?** The curve over 50-800 steps is U-shaped (Section 3.2). Run width 64 for 6,400 steps and probe at 800, 1,600, 3,200 and 6,400. If C_0.05 passes 20 tokens, the "about 10 tokens" claim is a short-training effect.
   `python3 testbed/train.py --data data/fineweb_v1024 --d 64 --layers 2 --heads 4 --seq 128 --batch 16 --steps 6400 --sched const --lr 0.02 --probe_at 800,1600,3200,6400 --tag long`

2. **Width at 10x the tokens.** Repeat the width sweep (32-192) at 8,000 steps. A positive width slope there would mean width needs tokens before it uses context, the Kaplan et al. (2020) pattern.

3. **Larger widths.** Widths 256, 384 and 512 at 2 layers (2-6M parameters) at 800 and 3,200 steps. The current sweep stops at 1.3M parameters.

4. **Training window.** Train width 64 at `--seq 32` and `--seq 512` and probe with the same 3,072 targets (`--probe_len 256` fixed; the probe reads at most the training window). If C stays near 10 at seq 512, the training window does not set context used at this scale.

5. **Vocabulary.** With 1,024 tokens one token is about 2.5 characters. Rebuild the data at vocab 8,192 (`testbed/prepare_data.py --vocab 8192`) and repeat width 64. If C in tokens falls while C in characters stays put, context used is a text property, not a model property.

6. **Which tokens use long context?** Split the 3,072 targets by whether the target token already appeared in the previous 128 tokens. Sun et al. (2021) found long context helps mainly such copied tokens. If C for repeated targets is 60+ tokens, the average hides an induction-head effect.

7. **Learning rate decay.** Every run here is constant-rate. Add `--sched wsd --decay 0.2` and compare C at the end of decay with C before decay at the same step.

8. **Sliding-window training as a free saving.** If a window of 32 matches full attention on loss (Section 3.3), train all widths with `--attn_window 32` and check the loss gap stays under 0.01 nats.
