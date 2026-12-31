#!/usr/bin/env bash

TASKS=(arc_challenge anli commonsense_qa date strategy_qa table_mwp)

for t in "${TASKS[@]}"; do
    results_file="results/${t}_results.txt"
    echo "▶️  SFT on $t"
    accelerate launch distill_naive.py\
        --task    "$t" \
        --model   mistralai/Mistral-7B-Instruct-v0.3 \
        --epochs  0 \
        --bs      4 \
        --max_len 1024 \
        --lr      5e-6 > "$results_file" 
done

