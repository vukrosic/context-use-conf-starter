# Baselines: how many tokens of context does a model use?

Score on this pack's test: each method predicts context used C (the fewest tokens of context after which loss stays within 0.05 nats of the full-window loss) for the 50 context curves of the 10 full-attention runs (5 training steps each). Score = median absolute log2 error against the measured C, in octaves (0 is exact, 1 is a factor of 2). Numbers from runs/summary.json, written by analysis/context_used.py.

| # | Method or rule | Source | What it predicts | How to score it here | Score |
|---|---|---|---|---|---|
| 1 | Per-token power law L(c) = L_inf + B c^-alpha | Kaplan et al. 2020 (arXiv:2001.08361) | C where the fitted curve comes within 0.05 nats of L_inf, (B/0.05)^(1/alpha) | fit each curve, compare with measured C | 0.21 octaves |
| 2 | Mean loss of a c-token window (loss vs window length) | Xiong et al. 2023 (arXiv:2309.16039) | C where the window-mean loss comes within 0.05 nats of its 128-token value | cumulative mean of each curve | 1.58 octaves (about 3 times too late) |
| 3 | Context stops helping once loss is within 1% of the full-context loss | Khandelwal et al. 2018 (arXiv:1805.04623) | C at a relative margin of 1% | same curve, relative margin | 0 octaves (1% of a 4-5 nat loss is about 0.05 nats) |
| 4 | The model uses its trained window | An et al. 2024 (arXiv:2410.18745) test this assumption | C = 128 | constant 128 | 4.42 octaves (about 21 times too long) |
| 5 | In-context learning score: loss at an early position minus loss at a late one | Olsson et al. 2022 (arXiv:2209.11895) | ranks models by how much late context helps | loss at 10 minus loss at 100 tokens, Spearman rank correlation with C | 0.94 |
| | One constant for every curve (plain, extra row) | this pack | C = 6, the median measured C | constant | 0.42 octaves |
