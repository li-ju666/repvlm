#!/usr/bin/env bash

for i in {0..9}; do
    echo "$i"
    wget https://huggingface.co/datasets/Leonardo6/laion10m/resolve/main/0000$i.tar
done
