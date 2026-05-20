#!/usr/bin/env bash

for i in {0..6}; do
    echo "$i"
    wget https://huggingface.co/datasets/clip-benchmark/wds_imagenet1k/resolve/main/test/$i.tar
done

wget https://huggingface.co/datasets/clip-benchmark/wds_imagenet1k/resolve/main/classnames.txt