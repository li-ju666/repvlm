#!/bin/bash

EXE="uv run"

proxy_datasets=(
    "cc"
    # "laion"
    # "datacomp"
)

eval_datasets=(
    "cifar100"
    "objectnet"
    "imagenet1k"
    "imagenetr"
    "imagenets"
    "food101"
)

for dataset in "${proxy_datasets[@]}"; do
    $EXE -m embed.proxy "$dataset"
done

for dataset in "${eval_datasets[@]}"; do
    $EXE -m embed.eval "$dataset"
done
