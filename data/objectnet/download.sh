#!/usr/bin/env bash

for i in {0..5}; do
    echo "$i"
    wget https://huggingface.co/datasets/djghosh/wds_objectnet_test/resolve/main/test/$i.tar
done

wget https://huggingface.co/datasets/djghosh/wds_objectnet_test/resolve/main/classnames.txt