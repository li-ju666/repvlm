#!/usr/bin/env bash

for i in {000..099}; do
    echo "$i"
    wget https://huggingface.co/datasets/wjn922/Recap-Datacomp-1B_tars_part8/resolve/main/shards/shard_000$i.tar
done
