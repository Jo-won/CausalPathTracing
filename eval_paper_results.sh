#!/bin/bash
GPU=0
IMAGENET_ROOT=data/ImageNet1k
OFFICEHOME_ROOT=data/OfficeHome

IMAGENET_ROOT=$(realpath -m $IMAGENET_ROOT)
OFFICEHOME_ROOT=$(realpath -m $OFFICEHOME_ROOT)
ROOT=$(cd "$(dirname "$0")" && pwd)
P=$ROOT/CPT/paper_results/traced_causal_paths

cd $ROOT/CPT/language
for d in rome_factual_1000 lama_trex; do
    for m in gpt2-xs pythia-14m pythia-1b; do
        bash scripts/evaluate.sh $P/language/${d}_${m} $m $d $GPU
    done
done

cd $ROOT/CPT/vision
for d in imagenet officehome; do
    for m in vit-tiny deit-tiny; do
        bash scripts/evaluate.sh $P/vision/${d}_${m/-/_} $m $d $GPU \
            --imagenet_root $IMAGENET_ROOT --officehome_root $OFFICEHOME_ROOT
    done
done
