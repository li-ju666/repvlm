#!/usr/bin/env bash

for i in {0..4}; do
    echo "$i"
    wget https://huggingface.co/datasets/clip-benchmark/wds_food101/resolve/main/test/$i.tar
done

wget https://huggingface.co/datasets/clip-benchmark/wds_food101/resolve/main/classnames.txt
