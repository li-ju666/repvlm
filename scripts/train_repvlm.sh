#! /usr/bin/bash

EXE="uv run"

datasets=(
    "cc"
    # "datacomp"
    # "laion"
    )

seeds=(
    0
    # 1
    # 2
    # 3
    # 4
    )

for dataset in "${datasets[@]}"; do
    for seed in "${seeds[@]}"; do
        echo "Training on dataset $dataset with seed $seed"
        ${EXE} -m train.repvlm --dataset $dataset --seed $seed
    done
done
