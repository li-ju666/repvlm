#!/usr/bin/env bash

for i in {000..199}; do
    echo "$i"
    wget https://huggingface.co/datasets/pixparse/cc3m-wds/resolve/main/cc3m-train-0$i.tar
done