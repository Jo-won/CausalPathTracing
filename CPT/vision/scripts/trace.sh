#!/bin/bash
MODEL=${1:-vit-tiny}
DATASET=${2:-imagenet}
GPU=${3:-0}
shift 3 2>/dev/null
python main.py \
    --save_root jobs \
    --model "$MODEL" \
    --dataset "$DATASET" \
    --gpu "$GPU" \
    --num_noise_sample 100 \
    --efficient_mode \
    --slightly_quiet_mode \
    --detailed_save \
    "$@"
