#!/bin/bash
MODEL=${1:-pythia-14m}
DATASET=${2:-rome_factual_1000}
GPU=${3:-0}
shift 3 2>/dev/null
python main.py \
    --save_root jobs \
    --model "$MODEL" \
    --dataset_type "$DATASET" \
    --gpu "$GPU" \
    --num_noise_sample 100 \
    --except_stopword \
    --efficient_mode \
    --slightly_quiet_mode \
    --detailed_save \
    "$@"
