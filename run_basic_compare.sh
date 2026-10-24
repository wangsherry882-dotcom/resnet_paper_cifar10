#!/bin/bash

set -e

echo "=========================================="
echo "Basic ResNet efficiency experiments"
echo "=========================================="

for depth in 44 56 110
do
    echo ""
    echo "=========================================="
    echo "Training Basic ResNet-$depth"
    echo "=========================================="

    python -u train.py \
        --depth $depth \
        --variant basic \
        --seed 1 \
        --batch-size 128 \
        --workers 4 \
        --max-iters 64000 \
        --eval-every 1000 \
        --log-every 100
done

echo ""
echo "=========================================="
echo "ALL BASIC EXPERIMENTS FINISHED"
echo "=========================================="
