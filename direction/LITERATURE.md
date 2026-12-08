# Closest published work

Closest paper: Kaplan et al. 2020 (arXiv 2001.08361, Scaling Laws for Neural Language Models): per-token test loss falls as a power law in token position, and larger models gain more at later positions (their Figures 20-21, 768 to 1.5B non-embedding parameters, 1,024-token context, Adam-type training). They fit the curve's slope; they do not report a position where the curve stops falling, or how that position moves with width, depth and training steps.

Other close work:
- Khandelwal et al. 2018 (arXiv 1805.04623, Sharp Nearby, Fuzzy Far Away): LSTM language models use about 200 tokens of context; word order matters only within about the last 50. LSTMs, one size, context ablation by shuffling and dropping.
- Olsson et al. 2022 (arXiv 2209.11895, In-context Learning and Induction Heads): in-context learning score = loss at token 500 minus loss at token 50; it appears abruptly with induction heads, which need 2+ layers; similar across sizes after the phase change.
- Sun et al. 2021 (arXiv 2109.09115, Do Long-Range Language Models Actually Use Long-Range Context?): context beyond about 2k tokens barely lowers loss for long-range transformers, except on a small share of tokens.
- Xiong et al. 2023 (arXiv 2309.16039, Effective Long-Context Scaling of Foundation Models): validation loss vs context length follows a power law with a constant; larger models have a steeper curve (7B-70B).
- Shi et al. 2025 (arXiv 2502.01481, Intrinsic Entropy of Context Length Scaling in LLMs): theory and experiments for loss vs context length, with a best context length that grows with training data size.
- Hsieh et al. 2024 (arXiv 2404.06654, RULER) and An et al. 2024 (arXiv 2410.18745): "effective context length" of large models measured by retrieval tasks, usually well below the trained length. Task-based, at 7B+ scale.

Verdict: PARTLY KNOWN, narrow claim. 2018 only, OpenAlex searches added Sun et al. 2021, Olsson et al. 2022, Shi et al. 2025. Known: loss per position falls with position; bigger models gain more late (Kaplan); induction heads need 2 layers (Olsson). Not found: a measured "context used" position (where per-position loss comes within a fixed margin of its end value) and its trend with width, depth and training steps at 0.1M-20M parameters, with a sliding-window control.

Gap this starter takes: measure the position past which per-position loss stops falling (3 margins), and how it grows with width, depth and training steps in small Muon-trained transformers, with a sliding-window attention control that must stop at its window.
