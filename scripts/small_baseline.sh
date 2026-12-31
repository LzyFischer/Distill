#!/usr/bin/env bash
set -e
export HF_HOME=$HOME/.cache/huggingface

DATASETS=(anli)

for TASK in "${DATASETS[@]}"; do
  python distill_naive.py \
      --task "$TASK" \
      --model Qwen/Qwen2.5-3B-Instruct \
      --epochs 10 --bs 4 --eval_bs 8 \
      | tee "logs/ablation1_Qwen_${TASK}.log"
done