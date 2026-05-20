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

EXE="uv run"

for dataset in "${datasets[@]}"; do
    for seed in "${seeds[@]}"; do
        ${EXE} -m train.wclip --dataset $dataset --seed $seed
        ${EXE} -m train.gmm --dataset $dataset --seed $seed
        ${EXE} -m train.conformity --dataset $dataset --seed $seed
        ${EXE} -m train.probvlm --dataset $dataset --seed $seed
    done
done
