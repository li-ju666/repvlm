#!/usr/bin/env bash

for i in {0..3}; do
    echo "$i"
    wget https://huggingface.co/datasets/clip-benchmark/wds_imagenet-r/resolve/main/test/$i.tar
done

wget https://huggingface.co/datasets/clip-benchmark/wds_imagenet-r/resolve/main/classnames.txt