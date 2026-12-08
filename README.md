<!-- starter-top:start -->
# Trained on 1.6M Tokens, Small Language Models Use About Ten Tokens of Context

**Paper starter** · Memory, facts and context · no GPU needed · reproduce check: 8 runs of about 10 s each on a laptop CPU

![Main result](figs/fig1_main.png)

**Question:** Past which token position does per-position loss stop falling, and how does that position grow with width, depth and training length?

**Result:** Small transformers trained on 128-token windows stop improving after 6-9 tokens of context, at every width (92k-1.3M parameters) and depth (1-6 layers) tested, and cutting attention to the last 8 tokens costs no loss.

[Read the paper (PDF)](PAPER.pdf) · [Next experiments](direction/IDEAS.md) · [Closest papers](direction/LITERATURE.md) · [Baselines](baselines/README.md)

## Take this starter

Click **Fork** at the top right. The copy is yours to run, change and write up. [See who else is working on it](https://github.com/vukrosic/context-use-conf-starter/forks).

## Start in 60 seconds

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/vukrosic/context-use-conf-starter?quickstart=1)

This opens the repo in your browser with everything installed. Then run `./reproduce.sh` in the terminal.

On your own computer:

```bash
git clone https://github.com/vukrosic/context-use-conf-starter
cd context-use-conf-starter
pip install -r requirements-train.txt
./reproduce.sh
```

The first run downloads one FineWeb-Edu shard (about 95 MB) once and builds the token files. If the download stops, run it again: it resumes where it stopped.

## Your first experiment

Each one runs on a laptop CPU in minutes. Commands start from the pack root; add `--out runs/mine.jsonl` and read the result with `python3 analysis/context_used.py` (point it at your file by copying rows into `runs/main.jsonl`).

**Does context used grow with training past 800 steps?** The curve over 50-800 steps is U-shaped (Section 3.2). Run width 64 for 6,400 steps and probe at 800, 1,600, 3,200 and 6,400. If C_0.05 passes 20 tokens, the "about 10 tokens" claim is a short-training effect.
   `python3 testbed/train.py --data data/fineweb_v1024 --d 64 --layers 2 --heads 4 --seq 128 --batch 16 --steps 6400 --sched const --lr 0.02 --probe_at 800,1600,3200,6400 --tag long`

Write down which result you expect before you run it. More questions: [direction/IDEAS.md](direction/IDEAS.md).

## Paste this into your AI

```text
I am working on the research starter in this repo: "Trained on 1.6M Tokens, Small Language Models Use About Ten Tokens of Context".
1. Read README.md, PAPER.md, direction/DIRECTION.md and direction/IDEAS.md.
2. Run ./reproduce.sh and check that every run matches its expected result. If one does not, stop and tell me.
3. Explain the main result to me in 3 plain sentences and show the main table.
4. Take question 1 from direction/IDEAS.md. Before running anything, write down which result would support it and which would reject it.
5. Run it on CPU, each run 10 seconds or less. Save the rows to runs/ideas.jsonl. Do not change the settings that grid.jsonl uses.
6. Show me the new numbers next to the paper's numbers in one table, and tell me in one sentence what we learned.
```

## About this starter

<!-- starter-top:end -->
Paper starter: a small-scale paper draft plus a ready research environment. The paper is PAPER.pdf.

Finding: in ten transformers of 92k-1.3M parameters trained for 1.6M tokens on 128-token windows, the loss stops improving after 6-9 tokens of context (within 0.05 nats of the full-window loss), at every width and depth tested. Cutting attention to the last 8 tokens does not cost loss; it lowers it early in training.

The question: a model trained on 128-token windows can look back 127 tokens, but past some point extra context stops lowering its loss. Where is that point, and how does it move with model width, depth and training steps?

The measurement: the same 3,072 validation tokens are read with 1, 2, ..., 128 tokens of context in front of them. "Context used" is the fewest tokens of context after which the loss stays within a fixed margin (0.02, 0.05 or 0.10 nats) of the loss with the full window. A model whose attention is cut to a short window is the control: it must stop at its window.

## What is inside

| Path | What it is |
|---|---|
| `PAPER.md`, `PAPER.pdf` | The paper draft (two-column ICML preprint) and its source. |
| `testbed/` | Decoder-only transformer (RMSNorm, RoPE, QK-norm, SwiGLU, untied head), Muon on block matrices, Adam on embeddings, norms and head. The probe-at option reads the context curve at chosen steps; the attention-window option limits attention to the last N tokens. |
| `data/` | FineWeb-Edu, BPE vocabulary of 1,024 tokens (see `data/README.md`). |
| `runs/main.jsonl` | The 12 training runs, each with context curves at 50, 100, 200, 400 and 800 steps. |
| `runs/summary.json` | Context used for every run, step and margin, the fitted slopes and the baseline scores. |
| `analysis/context_used.py` | Reads the runs, writes `runs/summary.json` and the figures. |
| `baselines/README.md` | 5 published ways to read how much context a model uses, scored on this pack's runs. |
| `direction/` | `DIRECTION.md` (finding and what is not shown yet), `IDEAS.md` (open questions), `LITERATURE.md` (closest papers). |
| `grid.jsonl`, `reproduce.sh` | 8 short 200-step runs (about 10 s each on one CPU thread) and their expected losses; `reproduce.sh` reruns them and checks each loss. |

## Quick start

```bash
pip install -r requirements-train.txt
python3 -I testbed/prepare_data.py --vocab 1024
python3 testbed/train.py --data data/fineweb_v1024 --d 64 --layers 2 --heads 4 --seq 128 --batch 16 \
  --steps 200 --sched const --lr 0.02 --probe_at 100,200 --tag first --out runs/mine.jsonl
python3 analysis/context_used.py
```

## Build the paper

```bash
python3 paper/build_pdf.py "$PWD"   # PAPER.md to PAPER.pdf and paper-conf/arxiv-source.tar.gz
```

Scale: 92k-1.3M parameters, CPU only, no GPU check has been run.

<!-- starter-footer:start -->

## Talk to others working on it

- Free AI researcher Discord: https://discord.gg/6AbXGpKTwN
- AI Research School on Skool: https://www.skool.com/become-ai-researcher-2669

<!-- starter-footer:end -->
