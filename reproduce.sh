#!/bin/sh
# Main protocol: grid.jsonl, 8 short runs of about 10 s each on one laptop CPU thread (200 steps):
# widths 32, 48, 64 at 2 layers, width 64 at 1 layer, and attention windows 8 and 32. Each loss is checked
# against the stored value; the window-8 runs end 0.06-0.20 nats below full attention at the same width.
set -e
cd "$(dirname "$0")"
[ -d data/fineweb_v1024 ] || python3 -I testbed/prepare_data.py --vocab 1024
rm -f runs/repro.jsonl
python3 analysis/run_grid.py grid.jsonl runs/repro.jsonl --threads 1 --device cpu
python3 analysis/check_repro.py grid.jsonl runs/repro.jsonl
