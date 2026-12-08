# Trained on 1.6M Tokens, Small Language Models Use About Ten Tokens of Context

## Abstract

A language model trained on 128-token windows can look back across the whole window, but how far back does its loss keep improving? We read the same validation tokens with 1 to 128 tokens of context in front of them and define context used as the fewest tokens after which the loss stays within a small fixed margin of its full-window value. Kaplan et al. (2020) showed that per-token loss falls as a power law in position and that larger models gain more late in the window; they did not locate where the fall stops. In ten small Muon-trained transformers of different width and depth, context used is 6-9 tokens, and neither width nor depth moves it. Limiting attention to the last 8 tokens costs nothing: it lowers the loss early in training at all three widths tested, and the gap closes by the end of training. Context used first falls, then rises again during training. Every model has at most 1.3M parameters and sees 1.6M training tokens, so longer training may lengthen the context it uses.

![](figs/fig1_main.png)

**Figure 1.** Small models stop using context after about ten tokens, at every width. (a) Loss on the same 3,072 validation tokens when the model sees c tokens before each one, minus the mean loss at 113-128 tokens of context, after 800 training steps. Blue lines: 2-layer models of width 32 to 192 (parameters in brackets). Dashed: width 64 with attention limited to the last 8 or 32 tokens, drawn against the full-attention width-64 model; the dotted vertical lines mark how far back two such layers can reach (15 and 63 tokens). Horizontal dotted lines: the three margins. (b) Context used, the fewest tokens of context after which the loss stays within the margin of its full-window value, against parameters. Weakest point: the curves stop at 1.6M training tokens.

## 1 Introduction

A transformer trained on windows of T tokens can attend to every earlier token in the window. Whether it gains from them is a separate question. The usual way to ask it is to plot loss against token position (Kaplan et al., 2020) or loss against window length (Xiong et al., 2023), fit a power law, and read the slope. A slope does not say where the curve becomes flat, and that point is what a person choosing a training window, an attention window or a cache size needs.

We measure that point directly. For a fixed set of validation tokens, we record the loss when the model sees 1, 2, ..., 128 tokens before each one. The resulting curve L(c) uses the same targets at every c, so it is not moved by which text happens to sit at which position. Context used, C, is the fewest tokens of context after which L(c) stays within a margin m of its full-window value. We report three margins, 0.02, 0.05 and 0.10 nats, so no claim rests on one choice.

Our claims, all for 92k-1.3M parameter models trained for at most 1.6M tokens:

1. **Context used is about ten tokens.** After 800 steps it is 6-9 tokens at a margin of 0.05 nats, in all 10 full-attention models. Tokens 33-128 together lower loss by less than 0.01 nats.
2. **Width and depth do not move it.** Over a 14-fold range of parameters, C changes by −0.01 ± 0.11 octaves per doubling. From 1 to 6 layers at width 64, C at 0.05 nats stays at 8-9 tokens.
3. **A short attention window costs nothing.** At width 64, a model whose attention sees only the last 8 tokens ends 0.016 nats below full attention after 800 steps and 0.14 nats below it after 200 steps; at 200 steps the gap is 0.06, 0.13 and 0.20 nats at widths 32, 48 and 64 (Section 3.3).
4. **Context used is not monotone in training.** Its median falls from 10.5 tokens at 100k training tokens to 4 at 400k, then rises to 8.5 at 1.6M.

## 2 Setup

**Model and optimizers.** A decoder-only transformer with RMSNorm (Zhang & Sennrich, 2019), rotary position embeddings (Su et al., 2021), QK-norm (Henry et al., 2020), a SwiGLU MLP (Shazeer, 2020), no biases and an untied output head. Muon (Jordan et al., 2024; Nesterov momentum 0.95, 5 Newton-Schulz steps) updates the block matrices; Adam updates the embeddings, the output head and the norm gains. Text is FineWeb-Edu (Penedo et al., 2024) with a BPE vocabulary of 1,024 tokens. Every run trains on 128-token windows, batch 16, at a constant learning rate of 0.02 after a 5% warmup, for 800 steps (1.6M tokens). Head size is 16.

**Runs.** Widths 32, 48, 64, 96, 128 and 192 at 2 layers (92k-1.3M parameters); 1, 3, 4 and 6 layers at width 64; and two controls at width 64 and 2 layers whose attention sees only the last 8 or 32 tokens. That is 12 runs. Each run reads the context curve at 50, 100, 200, 400 and 800 steps, so each run also gives a 5-point training-length sweep. With a constant learning rate, an early reading is the model a shorter run would give, up to the missing decay.

**The context curve.** We pick 12 stretches of 256 validation tokens spread evenly over the validation text (3,072 target tokens). For each target token and each c from 1 to 128, the model reads the c tokens just before it and we record its loss on that token. The curve L(c) is the mean loss over the 3,072 targets. Every point of the curve uses the same targets, so its shape is not moved by which text lands at which position. A window that starts mid-document sees the end of the previous text, exactly as in training.

**Context used.** End loss L_end is the mean of L(c) for c = 113-128. Context used C_m is the fewest tokens of context after which L(c) stays within m nats of L_end. We report m = 0.02, 0.05 and 0.10. Example: if L(1) = 4.8, L(8) = 4.04, L(16) = 3.99 and L_end = 3.99, then C_0.05 = 8. As a check that does not depend on the loss scale, we also compute the point where 95% of the total gain L(1) − L_end is reached.

## 3 Results

### 3.1 About ten tokens, at every width

After 800 steps, the six 2-layer models of width 32 to 192 reach their full-window loss within 0.05 nats after 6, 9, 9, 6, 6 and 8 tokens (Figure 1). At 0.02 nats the range is 9-15 tokens; at 0.10 nats it is 4-5. Over all 10 full-attention models, going from 1 to 8 tokens of context lowers the loss by 0.55-0.84 nats, while going from 32 to 128 tokens changes it by −0.004 to +0.003 nats. The 95%-of-gain check gives 6-11 tokens.

Width does not move this point. A straight-line fit of log C against log parameters gives a slope of −0.01 ± 0.11 at 0.05 nats, −0.09 ± 0.11 at 0.02 and +0.01 ± 0.06 at 0.10. None differs from zero, and the largest model (1.3M parameters) sits inside the range of the smaller ones. Larger models do reach a lower loss (4.28 at width 32, 3.88 at width 192), and they reach it with the same ten tokens. This matches Kaplan et al. (2020) in one respect, larger models gain more overall, but not in where the gain comes from: here the extra gain sits at positions 2-16, not at late positions.

### 3.2 Context used falls, then rises, during training

Figure 2a follows C at 0.05 nats through training. At 50 steps (100k tokens) the models gain 0.22-0.48 nats from context, and the gain is spread thin: C is 6-22 tokens (median 10.5). By 200 steps (400k tokens) the gain is 0.21-0.34 nats and C drops to 3-6 tokens (median 4), the range of a model that reads one or two previous words. From 200 to 800 steps the gain grows to 0.58-0.88 nats and C climbs back to 6-9 tokens (median 8.5). In all 10 full-attention models the smallest C falls at an interior step (100, 200 or 400), at 200 steps in 8 of them (width 192 has its minimum at 100 steps; width 32 barely moves, 5-6 tokens, and ties at 100-400). The 95%-of-gain check shows the fall (median 21.5 tokens at 50 steps, 8.5 at 200) but only a flat tail afterwards (9.5 at 400, 9 at 800), so the rise rests on the absolute margins.

A plausible reading, not tested here: at first the model averages the whole window into a topic estimate, which helps a little at every distance; then it learns word-to-word statistics, which use only the last few tokens; then it learns longer phrases.

![](figs/fig2_steps_depth.png)

**Figure 2.** (a) Context used at a margin of 0.05 nats against training steps for the six widths; one step is 2,048 tokens. Widths 48-128 fall to a minimum at 200 steps and rise after it; width 32 stays at 5-6 tokens and width 192 has its minimum at 100 steps. (b) Context used against depth at width 64 after 800 steps, for the three margins. Weakest point: one width for the depth sweep.

### 3.3 Depth, and the attention-window control

From 1 to 6 layers at width 64, C at 0.05 nats is 9, 9, 8, 9 and 9 tokens after 800 steps (Figure 2b). A single-layer model, which cannot form the two-layer induction circuits of Olsson et al. (2022), uses as much context as a 6-layer one. Depth lowers the loss (4.08 at 1 layer, 3.98 at 6) without lengthening the context it uses.

The control limits attention to the last w tokens in every layer. With 2 layers a model can then reach back 2(w − 1) + 1 tokens: 15 for w = 8 and 63 for w = 32. Its curve must be flat beyond that reach, and it is: the w = 8 model's loss changes by less than 0.0001 nats from 15 to 128 tokens (Figure 1a, dashed). The useful number is the cost. If the full-attention model gained from tokens beyond 15, the w = 8 model would end above it. It ends below it at every step after 50 (table below: loss at 113-128 tokens of context on the 3,072 probe tokens, width 64, 2 layers):

| Steps | Full attention | Window 32 | Window 8 |
|---|---|---|---|
| 200 | 4.569 | 4.512 | 4.429 |
| 400 | 4.272 | 4.220 | 4.182 |
| 800 | 4.030 | 4.014 | 4.014 |

The w = 8 model is also lower at every context length, by 0.14 nats at 1 token and 0.07 nats at 8 tokens after 800 steps. The early gap grows with width: in the short 200-step reproduction runs, window 8 lowers the validation loss by 0.06, 0.13 and 0.20 nats at widths 32, 48 and 64. A plausible reading: full attention spends its early training learning to ignore distant tokens, which a window gives for free. This fits Press et al. (2021) and Zhu et al. (2025), who found that short training inputs speed up early training; here the inputs stay 128 tokens long and only the attention is cut. The gap shrinks with training (0.14 nats at 200 steps, 0.016 at 800), so it may close or reverse in longer runs.

### 3.4 How well published readings predict context used

We scored five published ways to read context use against the measured C at 0.05 nats, over the 50 curves of the 10 full-attention models (5 steps each); the error is the absolute log2 ratio, in octaves.

| Reading | Source | Median error |
|---|---|---|
| Power law L_inf + B·c^−α, solved for L − L_inf = m | Kaplan et al. (2020) | 0.21 octaves |
| Mean loss of a c-token window | Xiong et al. (2023) | 1.58 octaves |
| Within 1% of the full-context loss | Khandelwal et al. (2018) | 0 octaves |
| The trained window, 128 tokens | An et al. (2024) | 4.42 octaves |
| One constant, the median C of all curves | plain extra row | 0.42 octaves (C = 6) |
| Loss at 10 minus loss at 100 tokens | Olsson et al. (2022) | Spearman 0.94 with C |

The power-law fit places the stopping point within a factor of 1.16, better than one constant for all curves (a factor of 1.34), but it needs the whole curve first, and then the direct reading is free. Reading the mean loss of a c-token window, as window-length studies do, places the point about 3 times too late, because the window mean keeps falling long after the per-token loss has stopped (Figure 3). The 1% rule of Khandelwal et al. (2018) is our 0.05-nat margin at a loss of 4-5 nats, so it agrees by construction. Assuming the model uses its whole training window is wrong by a factor of about 21. The in-context learning score of Olsson et al. (2022) ranks curves almost the same way C does.

![](figs/fig3_window_avg.png)

**Figure 3.** The same width-64 model read two ways after 800 steps. Blue: loss at position c, as in this paper. Orange: mean loss of a window of c tokens, the reading of window-length studies. The window mean crosses the 0.05-nat margin (dotted) much later, because early high-loss positions stay in its average.

## 4 Related work

Kaplan et al. (2020) found that per-token test loss falls as a power law in token position, L(t) ≈ L_inf + B·t^−α, and that larger models gain more at late positions (768 to 1.5B non-embedding parameters, 1,024-token windows). They fit the slope of the curve and do not report where it stops falling. Section 3.4 shows that their form, fitted to our curves, places the stopping point within 0.21 octaves of the measured one. Khandelwal et al. (2018) cut the context of LSTM language models and found that loss stops improving after about 200 tokens and that word order matters only in the last 50. Olsson et al. (2022) defined an in-context learning score, the loss at token 500 minus the loss at token 50, and tied its rise to induction heads, which need two or more layers. Sun et al. (2021) found that context beyond about 2,000 tokens barely helps long-range transformers. Xiong et al. (2023) fit validation loss against window length with a power law plus a constant for 7B-70B models. Shi et al. (2025) relate the best context length to training data size. Retrieval benchmarks such as RULER (Hsieh et al., 2024) measure an "effective context length" for large models by task success; An et al. (2024) find it is often well below the trained length. Press et al. (2021) and Zhu et al. (2025) found that training on short inputs first makes training faster and better at a fixed token budget; they change the input length, not the attention reach. Our measurement is the small-scale, loss-based version of that question, with a size and depth trend and a window control.

## 5 Limits and open questions

- **Short training.** Every run stops at 1.6M tokens, 1.3-18 training tokens per parameter. Kaplan et al. (2020) saw late-position gains grow with size in models trained far longer; context used here is still rising between 200 and 800 steps, so the "about ten tokens" may grow with training. This is the first thing to test (direction/IDEAS.md, question 1).
- **Small range.** 92k-1.3M parameters, 1-6 layers, one training window (128), one vocabulary (1,024 tokens, about 2.5 characters per token), one data set.
- **One run per setting.** Differences of one or two tokens in C between runs are within what a single curve can resolve.
- **Average over tokens.** A small share of tokens, such as repeated names, may use long context (Sun et al., 2021); the average hides them.

## References

- An, C., Zhang, J., Zhong, M., Li, L., Gong, S., Luo, Y., Xu, J., and Kong, L. Why does the effective context length of LLMs fall short? arXiv:2410.18745, 2024.
- Henry, A., Dachapally, P. R., Pawar, S., and Chen, Y. Query-key normalization for transformers. Findings of EMNLP 2020.
- Hsieh, C.-P., Sun, S., Kriman, S., Acharya, S., Rekesh, D., Jia, F., Zhang, Y., and Ginsburg, B. RULER: What's the real context size of your long-context language models? arXiv:2404.06654, 2024.
- Jordan, K., Jin, Y., Boza, V., You, J., Cesista, F., Newhouse, L., and Bernstein, J. Muon: An optimizer for hidden layers in neural networks. 2024. https://kellerjordan.github.io/posts/muon/
- Kaplan, J., McCandlish, S., Henighan, T., Brown, T. B., Chess, B., Child, R., Gray, S., Radford, A., Wu, J., and Amodei, D. Scaling laws for neural language models. arXiv:2001.08361, 2020.
- Khandelwal, U., He, H., Qi, P., and Jurafsky, D. Sharp nearby, fuzzy far away: How neural language models use context. ACL 2018. arXiv:1805.04623.
- Olsson, C., Elhage, N., Nanda, N., Joseph, N., DasSarma, N., Henighan, T., Mann, B., Askell, A., Bai, Y., Chen, A., et al. In-context learning and induction heads. arXiv:2209.11895, 2022.
- Penedo, G., Kydlíček, H., Lozhkov, A., Mitchell, M., Raffel, C., Von Werra, L., and Wolf, T. The FineWeb datasets: Decanting the web for the finest text data at scale. arXiv:2406.17557, 2024.
- Press, O., Smith, N. A., and Lewis, M. Shortformer: Better language modeling using shorter inputs. ACL 2021. arXiv:2012.15832.
- Shazeer, N. GLU variants improve transformer. arXiv:2002.05202, 2020.
- Shi, J., Ma, Q., Liu, H., Zhao, H., Hwang, J.-N., and Li, L. Intrinsic entropy of context length scaling in LLMs. arXiv:2502.01481, 2025.
- Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., and Liu, Y. RoFormer: Enhanced transformer with rotary position embedding. arXiv:2104.09864, 2021.
- Sun, S., Krishna, K., Mattarella-Micke, A., and Iyyer, M. Do long-range language models actually use long-range context? EMNLP 2021. arXiv:2109.09115.
- Xiong, W., Liu, J., Molybog, I., Zhang, H., Bhargava, P., Hou, R., Martin, L., Rungta, R., Sankararaman, K. A., Oguz, B., et al. Effective long-context scaling of foundation models. arXiv:2309.16039, 2023.
- Zhang, B. and Sennrich, R. Root mean square layer normalization. NeurIPS 2019.
- Zhu, T., Liu, Q., Wang, H., Chen, S., Gu, X., Pang, T., and Kan, M.-Y. SkyLadder: Better and faster pretraining via context window scheduling. NeurIPS 2025. arXiv:2503.15450.

## Appendix A. Context used for every run

Context used at a margin of 0.05 nats (C_0.05) at each training step, and at 800 steps also C_0.02, C_0.10, the 95%-of-gain point and the loss at 113-128 tokens of context.

| Run | Parameters | C_0.05 at 50 / 100 / 200 / 400 / 800 steps | C_0.02 | C_0.10 | 95% of gain | End loss |
|---|---|---|---|---|---|---|
| width 32, 2 layers | 0.09M | 6 / 5 / 5 / 5 / 6 | 12 | 4 | 9 | 4.282 |
| width 48, 2 layers | 0.15M | 6 / 8 / 4 / 6 / 9 | 15 | 5 | 11 | 4.141 |
| width 64, 2 layers | 0.24M | 10 / 8 / 6 / 7 / 9 | 15 | 5 | 10 | 4.030 |
| width 96, 2 layers | 0.42M | 14 / 10 / 4 / 5 / 6 | 9 | 4 | 6 | 3.980 |
| width 128, 2 layers | 0.66M | 22 / 12 / 3 / 5 / 6 | 9 | 4 | 7 | 3.988 |
| width 192, 2 layers | 1.28M | 11 / 3 / 4 / 8 / 8 | 13 | 5 | 8 | 3.880 |
| width 64, 1 layer | 0.18M | 12 / 8 / 5 / 8 / 9 | 15 | 6 | 11 | 4.076 |
| width 64, 3 layers | 0.29M | 10 / 7 / 3 / 6 / 8 | 12 | 5 | 9 | 4.026 |
| width 64, 4 layers | 0.34M | 11 / 6 / 4 / 6 / 9 | 13 | 5 | 9 | 4.024 |
| width 64, 6 layers | 0.45M | 9 / 5 / 4 / 6 / 9 | 12 | 5 | 9 | 3.983 |
| width 64, 2 layers, window 32 | 0.24M | 7 / 6 / 5 / 8 / 8 | 11 | 5 | 9 | 4.014 |
| width 64, 2 layers, window 8 | 0.24M | 3 / 3 / 3 / 4 / 4 | 6 | 3 | 5 | 4.014 |

## Appendix B. Code

The testbed trains each model and reads the context curve at the chosen steps (the probe-at rule); the attention-window rule limits every layer to the last w tokens. The analysis script reads all runs, computes context used for every run, step and margin, scores the five baselines and draws the three figures. The reproduce script reruns eight short 200-step runs (about 10 s each on one laptop CPU thread) and checks each loss against the stored value.
