# Research direction

- Question (one sentence): Past which token position does per-position loss stop falling, and how does that position grow with width, depth and training length?
- One-sentence result: Small transformers trained on 128-token windows stop improving after 6-9 tokens of context, at every width (92k-1.3M parameters) and depth (1-6 layers) tested, and cutting attention to the last 8 tokens costs no loss.
- Findings (numbers, runs, how they were checked):
  - Context used at 0.05 nats is 6-9 tokens after 800 steps in all 10 full-attention runs (9-15 at 0.02 nats, 4-6 at 0.10). From 32 to 128 tokens of context the loss changes by −0.004 to +0.003 nats (runs/summary.json, tail32).
  - Width slope of log C against log parameters: −0.01 ± 0.11 (0.05 nats), −0.09 ± 0.11 (0.02), +0.01 ± 0.06 (0.10). Depth 1-6 at width 64: 9, 9, 8, 9, 9 tokens.
  - Over training, median C falls from 10.5 tokens (50 steps) to 4 (200 steps) and rises to 8.5 (800 steps); the minimum is interior in all 10 runs. The 95%-of-gain check shows the fall but not the rise.
  - Control: attention cut to the last 8 tokens (reach 15 tokens with 2 layers) ends 0.016 nats below full attention after 800 steps and 0.14 below after 200 steps at width 64; at 200 steps the gap is 0.06, 0.13 and 0.20 nats at widths 32, 48 and 64 (grid.jsonl).
  - Baselines: Kaplan power-law fit predicts C within 0.21 octaves; the window-mean reading is 3 times too late; assuming the trained window is 21 times too long.
- Who it is for (one sentence): Anyone choosing a training window, an attention window or a cache size for small language models, and anyone who reads "loss vs context length" plots.
- What is not shown yet: training past 1.6M tokens (context used may grow; it is still rising at 800 steps), models above 1.3M parameters, other training windows and vocabularies, a GPU check, more than one run per setting.
