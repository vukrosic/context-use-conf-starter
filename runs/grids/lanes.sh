#!/bin/bash
# Two sequential lanes (at most 2 trainers), each launch waits for load < 3. Run on a rented CPU server from the pack root.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
B="nice -n 10 /opt/venv/bin/python testbed/train.py --data data/fineweb_v1024 --seq 128 --batch 16 --steps 800 --sched const --lr 0.02 --threads 1 --eval_tokens 65536 --probe_at 50,100,200,400,800"
run() { while [ "$(cut -d' ' -f1 /proc/loadavg | cut -d. -f1)" -ge 3 ]; do sleep 5; done; $B "$@" --out runs/main.jsonl >> runs/lanes.log 2>&1; }
laneA() { run --d 192 --layers 2 --heads 12 --tag d192_L2; run --d 32 --layers 2 --heads 2 --tag d32_L2; run --d 48 --layers 2 --heads 3 --tag d48_L2; run --d 64 --layers 6 --heads 4 --tag d64_L6; run --d 64 --layers 2 --heads 4 --attn_window 32 --tag d64_L2_w32; }
laneB() { run --d 128 --layers 2 --heads 8 --tag d128_L2; run --d 96 --layers 2 --heads 6 --tag d96_L2; run --d 64 --layers 2 --heads 4 --tag d64_L2; run --d 64 --layers 1 --heads 4 --tag d64_L1; run --d 64 --layers 3 --heads 4 --tag d64_L3; run --d 64 --layers 4 --heads 4 --tag d64_L4; run --d 64 --layers 2 --heads 4 --attn_window 8 --tag d64_L2_w8; }
laneA & sleep 20; laneB & wait
echo ALLDONE >> runs/lanes.log
