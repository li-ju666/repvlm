#!/usr/bin/env bash

for i in {0..3}; do
    echo "$i"
    wget https://huggingface.co/datasets/clip-benchmark/wds_vtab-cifar100/resolve/main/test/$i.tar
done

wget https://huggingface.co/datasets/clip-benchmark/wds_vtab-cifar100/resolve/main/classnames.txt


