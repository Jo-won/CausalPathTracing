#!/bin/bash
TRACE=$1; MODEL=$2; DATASET=$3; GPU=${4:-0}
COMMON="--gpu $GPU --model $MODEL --dataset_type $DATASET --num_noise_sample 100 --except_stopword --result_folder $TRACE"

python evaluate.py $COMMON --path_agg_type union --interv_target off_path \
    --path_fwd_rst_path $TRACE/path_forward_results
python evaluate.py $COMMON --path_agg_type min_block_wise --interv_target on_path \
    --path_fwd_rst_path $TRACE/path_forward_results
