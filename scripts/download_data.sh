#!/usr/bin/env bash
#
# Orchestrates the per-dataset data/<name>/download.sh scripts.
#
# Usage:
#   scripts/download_data.sh                    # all datasets
#   scripts/download_data.sh proxy              # proxy datasets only (cc, datacomp, laion)
#   scripts/download_data.sh eval               # eval datasets only
#   scripts/download_data.sh cifar100 food101   # named subset

set -u

proxies=(
    "cc"
    # "datacomp"
    # "laion"
)
evals=(cifar100 imagenet1k imagenetr imagenets food101 objectnet)

case "${1:-all}" in
    all)   targets=("${proxies[@]}" "${evals[@]}") ;;
    proxy) targets=("${proxies[@]}") ;;
    eval)  targets=("${evals[@]}") ;;
    *)     targets=("$@") ;;
esac

repo_root="$(cd "$(dirname "$0")/.." && pwd)"

for name in "${targets[@]}"; do
    dir="$repo_root/data/$name"
    script="$dir/download.sh"

    if [[ ! -f "$script" ]]; then
        echo "[skip] $name: no download.sh at $script"
        continue
    fi

    # Skip if at least one .tar is already present (cheap idempotency check;
    # delete the dir or individual tars to force a re-download).
    if compgen -G "$dir/*.tar" > /dev/null; then
        echo "[skip] $name: tars already present in $dir"
        continue
    fi

    echo "[run]  $name"
    ( cd "$dir" && bash download.sh ) || {
        echo "[fail] $name: download.sh exited non-zero" >&2
        exit 1
    }
done

echo "Done."
