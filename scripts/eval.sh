#! /usr/bin/bash

EXE="uv run"


proxies=(
    "cc"
    # "laion"
    # "datacomp"
)


evals=(
    "cifar100"
    "imagenet1k"
    "imagenetr"
    "imagenets"
    "food101"
    "objectnet"
)


seeds=(
    0
    # 1
    # 2
    # 3
    # 4
)


methods=(
    "norm"
    "wclip"
    "gmm"
    "conformity"
    "probvlm"
    "repvlm"
)


for proxy_ds in "${proxies[@]}"; do
    for eval_ds in "${evals[@]}"; do
        for seed in "${seeds[@]}"; do
            for method in "${methods[@]}"; do
                $EXE -m eval.unc_rmv --proxy_ds $proxy_ds --eval_ds $eval_ds --seed $seed --method $method
            done
        done
    done
done


for eval_ds in "${evals[@]}"; do
    for seed in "${seeds[@]}"; do
        $EXE -m eval.mcdo --eval_ds $eval_ds --seed $seed
    done
done
