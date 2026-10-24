#!/bin/bash

set -e

echo "=========================================="
echo "ResNet CIFAR-10 Ablation Experiments"
echo "=========================================="

echo ""
echo "========== Smoke Test: Basic =========="
python -u train.py \
    --depth 44 \
    --variant basic \
    --seed 1 \
    --batch-size 128 \
    --workers 4 \
    --smoke

echo ""
echo "========== Smoke Test: Plain =========="
python -u train.py \
    --depth 44 \
    --variant plain \
    --seed 1 \
    --batch-size 128 \
    --workers 4 \
    --smoke

echo ""
echo "========== Smoke Test: Bottleneck =========="
python -u train.py \
    --depth 44 \
    --variant bottleneck \
    --seed 1 \
    --batch-size 128 \
    --workers 4 \
    --smoke

echo ""
echo "=========================================="
echo "Experiment 1: Plain Networks"
echo "=========================================="

for depth in 20 32 44 56 110
do
    echo ""
    echo "------------------------------------------"
    echo "Training Plain network: baseline depth $depth"
    echo "------------------------------------------"

    python -u train.py \
        --depth $depth \
        --variant plain \
        --seed 1 \
        --batch-size 128 \
        --workers 4 \
        --max-iters 64000 \
        --eval-every 1000 \
        --log-every 100
done

echo ""
echo "=========================================="
echo "Experiment 2: Bottleneck Networks"
echo "=========================================="

for depth in 44 56 110
do
    echo ""
    echo "------------------------------------------"
    echo "Training Bottleneck network:"
    echo "baseline depth $depth"
    echo "------------------------------------------"

    python -u train.py \
        --depth $depth \
        --variant bottleneck \
        --seed 1 \
        --batch-size 128 \
        --workers 4 \
        --max-iters 64000 \
        --eval-every 1000 \
        --log-every 100
done

echo ""
echo "=========================================="
echo "ALL ABLATION EXPERIMENTS FINISHED"
echo "=========================================="
