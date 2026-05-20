#!/usr/bin/env bash

for i in {0..8}; do
    echo "$i"
    wget https://huggingface.co/datasets/clip-benchmark/wds_imagenet_sketch/resolve/main/test/$i.tar
done

wget https://huggingface.co/datasets/clip-benchmark/wds_imagenet_sketch/resolve/main/classnames.txt