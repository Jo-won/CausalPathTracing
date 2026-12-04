#!/bin/bash
TRACE=$1; MODEL=$2; DATASET=$3; GPU=${4:-0}
shift 4 2>/dev/null
python evaluate.py --gpu $GPU --model $MODEL --dataset $DATASET --num_noise_sample 100 \
    --result_folder $TRACE "$@"
