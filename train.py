import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from dataset import get_dataloaders
from models.resnet_cifar import (
    resnet20,
    resnet32,
    resnet44,
    resnet56,
    resnet110,
)


# ============================================================
# 不同 baseline depth 对应的模型构造函数
# ============================================================

MODEL_FACTORY = {
    20: resnet20,
    32: resnet32,
    44: resnet44,
    56: resnet56,
    110: resnet110,
}


# ============================================================
# 命令行参数
# ============================================================

def parse_args():

    parser = argparse.ArgumentParser(
        description="CIFAR-10 ResNet ablation experiments"
    )

    # --------------------------------------------------------
    # 原论文 CIFAR-10 baseline depth
    #
    # 20  -> n=3
    # 32  -> n=5
    # 44  -> n=7
    # 56  -> n=9
    # 110 -> n=18
    # --------------------------------------------------------

    parser.add_argument(
        "--depth",
        type=int,
        choices=[20, 32, 44, 56, 110],
        required=True
    )

    # --------------------------------------------------------
    # 网络结构实验
    #
    # basic:
    #     原论文 CIFAR-10 ResNet
    #
    # plain:
    #     去掉 residual connection
    #
    # bottleneck:
    #     将 BasicBlock 替换为
    #     1x1 -> 3x3 -> 1x1 Bottleneck
    # --------------------------------------------------------

    parser.add_argument(
        "--variant",
        type=str,
        choices=[
            "basic",
            "plain",
            "bottleneck"
        ],
        default="basic"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=128
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=4
    )

    parser.add_argument(
        "--max-iters",
        type=int,
        default=64000
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=1
    )

    parser.add_argument(
        "--eval-every",
        type=int,
        default=1000
    )

    parser.add_argument(
        "--log-every",
        type=int,
        default=100
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run only a short test instead of full training"
    )

    return parser.parse_args()


# ============================================================
# 固定随机种子
# ============================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    torch.cuda.manual_seed_all(seed)


# ============================================================
# 原论文学习率策略
# ============================================================

def get_learning_rate(depth, iteration):
    """
    Paper learning-rate schedule.

    ResNet-20/32/44/56:

        iteration 0-31999:
            lr = 0.1

        iteration 32000-47999:
            lr = 0.01

        iteration 48000-63999:
            lr = 0.001


    ResNet-110:

        first ~400 iterations:
            lr = 0.01

        after warm-up:
            return to normal schedule


    注意：

    bottleneck 实验仍然按照对应 baseline depth
    使用相同学习率策略。

    例如：

        --depth 110 --variant bottleneck

    仍使用 ResNet-110 的 warm-up。

    这样能够保证和 baseline 的训练策略一致。
    """

    if depth == 110 and iteration < 400:
        return 0.01

    if iteration < 32000:
        return 0.1

    if iteration < 48000:
        return 0.01

    return 0.001


# ============================================================
# 修改优化器学习率
# ============================================================

def set_optimizer_lr(optimizer, lr):

    for param_group in optimizer.param_groups:
        param_group["lr"] = lr


# ============================================================
# 测试集评估
# ============================================================

@torch.no_grad()
def evaluate(
    model,
    test_loader,
    criterion,
    device
):

    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in test_loader:

        images = images.to(
            device,
            non_blocking=True
        )

        labels = labels.to(
            device,
            non_blocking=True
        )

        outputs = model(images)

        loss = criterion(
            outputs,
            labels
        )

        batch_size = labels.size(0)

        total_loss += (
            loss.item() * batch_size
        )

        predictions = outputs.argmax(
            dim=1
        )

        total_correct += (
            predictions == labels
        ).sum().item()

        total_samples += batch_size

    average_loss = (
        total_loss /
        total_samples
    )

    accuracy = (
        100.0 *
        total_correct /
        total_samples
    )

    error = (
        100.0 -
        accuracy
    )

    return (
        average_loss,
        accuracy,
        error
    )


# ============================================================
# 主函数
# ============================================================

def main():

    args = parse_args()

    # --------------------------------------------------------
    # 固定随机种子
    # --------------------------------------------------------

    set_seed(args.seed)

    # --------------------------------------------------------
    # 检查 GPU
    # --------------------------------------------------------

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA is not available."
        )

    device = torch.device("cuda")

    # --------------------------------------------------------
    # 数据集
    # --------------------------------------------------------

    train_loader, test_loader = get_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.workers
    )

    # --------------------------------------------------------
    # 创建模型
    #
    # 例如：
    #
    # resnet56(variant="basic")
    # resnet56(variant="plain")
    # resnet56(variant="bottleneck")
    # --------------------------------------------------------

    model = MODEL_FACTORY[
        args.depth
    ](
        variant=args.variant
    )

    model = model.to(device)

    # --------------------------------------------------------
    # 获取模型结构信息
    # --------------------------------------------------------

    n = model.n

    actual_depth = model.actual_depth

    total_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    # --------------------------------------------------------
    # 显示实验配置
    # --------------------------------------------------------

    print("=" * 70)

    print(
        "CIFAR-10 ResNet ablation experiment"
    )

    print(
        f"Baseline depth: "
        f"ResNet-{args.depth}"
    )

    print(
        f"Variant: "
        f"{args.variant}"
    )

    print(
        f"Blocks per stage n: "
        f"{n}"
    )

    print(
        f"Actual network depth: "
        f"{actual_depth}"
    )

    print(
        f"Seed: "
        f"{args.seed}"
    )

    print(
        f"Batch size: "
        f"{args.batch_size}"
    )

    print(
        f"Device: "
        f"{torch.cuda.get_device_name(0)}"
    )

    print(
        f"Train samples: "
        f"{len(train_loader.dataset)}"
    )

    print(
        f"Test samples: "
        f"{len(test_loader.dataset)}"
    )

    print(
        f"Train batches per epoch: "
        f"{len(train_loader)}"
    )

    print(
        f"Trainable parameters: "
        f"{total_params:,}"
    )

    print("=" * 70)

    # --------------------------------------------------------
    # Loss
    # --------------------------------------------------------

    criterion = nn.CrossEntropyLoss()

    # --------------------------------------------------------
    # 初始学习率
    # --------------------------------------------------------

    initial_lr = get_learning_rate(
        args.depth,
        0
    )

    # --------------------------------------------------------
    # SGD
    #
    # 与之前 baseline 保持一致：
    #
    # momentum = 0.9
    # weight_decay = 1e-4
    # --------------------------------------------------------

    optimizer = optim.SGD(
        model.parameters(),
        lr=initial_lr,
        momentum=0.9,
        weight_decay=1e-4
    )

    # ========================================================
    # Smoke test
    # ========================================================

    if args.smoke:

        max_iters = 50

        eval_every = 25

        log_every = 10

        print(
            "SMOKE TEST MODE: "
            "50 iterations"
        )

    else:

        max_iters = args.max_iters

        eval_every = args.eval_every

        log_every = args.log_every

    # ========================================================
    # 实验名称
    #
    # 非常重要：
    #
    # 不再使用：
    #
    # resnet56_seed1
    #
    # 而使用：
    #
    # plain_resnet56_seed1
    # bottleneck_resnet56_seed1
    #
    # 防止覆盖以前的 baseline。
    # ========================================================

    run_name = (
        f"{args.variant}_"
        f"resnet{args.depth}_"
        f"seed{args.seed}"
    )

    checkpoint_dir = os.path.join(
        "checkpoints",
        run_name
    )

    log_dir = os.path.join(
        "logs",
        run_name
    )

    os.makedirs(
        checkpoint_dir,
        exist_ok=True
    )

    os.makedirs(
        log_dir,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 日志文件
    # --------------------------------------------------------

    log_path = os.path.join(
        log_dir,
        "training_log.csv"
    )

    summary_path = os.path.join(
        log_dir,
        "summary.json"
    )

    # --------------------------------------------------------
    # 保存实验配置
    # --------------------------------------------------------

    config_path = os.path.join(
        log_dir,
        "config.json"
    )

    config = {
        "baseline_depth": args.depth,
        "variant": args.variant,
        "n": n,
        "actual_depth": actual_depth,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "max_iters": max_iters,
        "seed": args.seed,
        "eval_every": eval_every,
        "log_every": log_every,
        "parameters": total_params,
        "optimizer": "SGD",
        "momentum": 0.9,
        "weight_decay": 1e-4,
    }

    with open(
        config_path,
        "w"
    ) as f:

        json.dump(
            config,
            f,
            indent=4
        )

    # ========================================================
    # 开始训练
    # ========================================================

    with open(
        log_path,
        "w",
        newline=""
    ) as csv_file:

        writer = csv.writer(
            csv_file
        )

        # ----------------------------------------------------
        # 新增：
        #
        # elapsed_seconds
        #
        # 这样以后可以直接比较训练时间。
        # ----------------------------------------------------

        writer.writerow([
            "iteration",
            "epoch",
            "learning_rate",
            "train_loss",
            "train_accuracy",
            "train_error",
            "test_loss",
            "test_accuracy",
            "test_error",
            "elapsed_seconds",
        ])

        global_step = 0

        epoch = 0

        # ----------------------------------------------------
        # 用于终端 log_every 输出
        # ----------------------------------------------------

        running_loss = 0.0

        running_correct = 0

        running_samples = 0

        # ----------------------------------------------------
        # 用于两次测试之间的训练统计
        # ----------------------------------------------------

        interval_loss = 0.0

        interval_correct = 0

        interval_samples = 0

        # ----------------------------------------------------
        # 最终结果
        # ----------------------------------------------------

        final_test_loss = None

        final_test_accuracy = None

        final_test_error = None

        # ----------------------------------------------------
        # 清空峰值显存统计
        # ----------------------------------------------------

        torch.cuda.reset_peak_memory_stats()

        # ----------------------------------------------------
        # GPU 是异步执行的。
        #
        # 正式计时前同步一次，
        # 这样起点更准确。
        # ----------------------------------------------------

        torch.cuda.synchronize()

        start_time = time.perf_counter()

        # ====================================================
        # Training Loop
        # ====================================================

        while global_step < max_iters:

            epoch += 1

            model.train()

            for images, labels in train_loader:

                if global_step >= max_iters:
                    break

                # ------------------------------------------------
                # 学习率
                # ------------------------------------------------

                lr = get_learning_rate(
                    args.depth,
                    global_step
                )

                set_optimizer_lr(
                    optimizer,
                    lr
                )

                # ------------------------------------------------
                # 数据送入 GPU
                # ------------------------------------------------

                images = images.to(
                    device,
                    non_blocking=True
                )

                labels = labels.to(
                    device,
                    non_blocking=True
                )

                # ------------------------------------------------
                # Forward + Backward
                # ------------------------------------------------

                optimizer.zero_grad()

                outputs = model(images)

                loss = criterion(
                    outputs,
                    labels
                )

                loss.backward()

                optimizer.step()

                # ------------------------------------------------
                # 当前 batch 统计
                # ------------------------------------------------

                batch_size = labels.size(0)

                predictions = outputs.argmax(
                    dim=1
                )

                running_loss += (
                    loss.item() *
                    batch_size
                )

                running_correct += (
                    predictions == labels
                ).sum().item()

                running_samples += batch_size

                interval_loss += (
                    loss.item() *
                    batch_size
                )

                interval_correct += (
                    predictions == labels
                ).sum().item()

                interval_samples += batch_size

                global_step += 1

                # =================================================
                # 终端输出
                # =================================================

                if (
                    global_step % log_every == 0
                    or global_step == 1
                ):

                    train_loss = (
                        running_loss /
                        running_samples
                    )

                    train_accuracy = (
                        100.0 *
                        running_correct /
                        running_samples
                    )

                    train_error = (
                        100.0 -
                        train_accuracy
                    )

                    elapsed = (
                        time.perf_counter() -
                        start_time
                    )

                    print(
                        f"Iter "
                        f"{global_step:5d}/"
                        f"{max_iters} | "
                        f"Epoch {epoch:3d} | "
                        f"LR {lr:.4f} | "
                        f"Loss "
                        f"{train_loss:.4f} | "
                        f"Train Acc "
                        f"{train_accuracy:.2f}% | "
                        f"Train Err "
                        f"{train_error:.2f}% | "
                        f"Time "
                        f"{elapsed:.1f}s"
                    )

                    running_loss = 0.0

                    running_correct = 0

                    running_samples = 0

                # =================================================
                # 测试
                # =================================================

                should_evaluate = (
                    global_step % eval_every == 0
                    or global_step == max_iters
                )

                if should_evaluate:

                    train_loss_interval = (
                        interval_loss /
                        interval_samples
                    )

                    train_accuracy_interval = (
                        100.0 *
                        interval_correct /
                        interval_samples
                    )

                    train_error_interval = (
                        100.0 -
                        train_accuracy_interval
                    )

                    (
                        test_loss,
                        test_accuracy,
                        test_error
                    ) = evaluate(
                        model,
                        test_loader,
                        criterion,
                        device
                    )

                    # --------------------------------------------
                    # 保证计时包含已经完成的 GPU 操作
                    # --------------------------------------------

                    torch.cuda.synchronize()

                    elapsed = (
                        time.perf_counter() -
                        start_time
                    )

                    print(
                        f"[EVAL] "
                        f"Iter "
                        f"{global_step} | "
                        f"Train Acc "
                        f"{train_accuracy_interval:.2f}% | "
                        f"Train Err "
                        f"{train_error_interval:.2f}% | "
                        f"Test Acc "
                        f"{test_accuracy:.2f}% | "
                        f"Test Err "
                        f"{test_error:.2f}% | "
                        f"Elapsed "
                        f"{elapsed:.1f}s"
                    )

                    writer.writerow([
                        global_step,
                        epoch,
                        lr,
                        train_loss_interval,
                        train_accuracy_interval,
                        train_error_interval,
                        test_loss,
                        test_accuracy,
                        test_error,
                        elapsed,
                    ])

                    csv_file.flush()

                    interval_loss = 0.0

                    interval_correct = 0

                    interval_samples = 0

                    final_test_loss = test_loss

                    final_test_accuracy = (
                        test_accuracy
                    )

                    final_test_error = (
                        test_error
                    )

                    model.train()

                # =================================================
                # 保存论文关键节点 checkpoint
                # =================================================

                if global_step in [
                    32000,
                    48000,
                    64000
                ]:

                    checkpoint_path = os.path.join(
                        checkpoint_dir,
                        f"iter_{global_step}.pt"
                    )

                    torch.save(
                        {
                            "baseline_depth":
                                args.depth,

                            "variant":
                                args.variant,

                            "n":
                                n,

                            "actual_depth":
                                actual_depth,

                            "parameters":
                                total_params,

                            "seed":
                                args.seed,

                            "iteration":
                                global_step,

                            "epoch":
                                epoch,

                            "model_state_dict":
                                model.state_dict(),

                            "optimizer_state_dict":
                                optimizer.state_dict(),
                        },
                        checkpoint_path
                    )

                    print(
                        f"Saved checkpoint: "
                        f"{checkpoint_path}"
                    )

        # ====================================================
        # 训练结束
        # ====================================================

        torch.cuda.synchronize()

        total_training_seconds = (
            time.perf_counter() -
            start_time
        )

        # ----------------------------------------------------
        # 峰值 GPU 显存
        # ----------------------------------------------------

        peak_gpu_memory_mb = (
            torch.cuda.max_memory_allocated() /
            1024 /
            1024
        )

        # ====================================================
        # 保存最终模型
        # ====================================================

        final_path = os.path.join(
            checkpoint_dir,
            "final.pt"
        )

        torch.save(
            {
                "baseline_depth":
                    args.depth,

                "variant":
                    args.variant,

                "n":
                    n,

                "actual_depth":
                    actual_depth,

                "parameters":
                    total_params,

                "seed":
                    args.seed,

                "iteration":
                    global_step,

                "epoch":
                    epoch,

                "total_training_seconds":
                    total_training_seconds,

                "peak_gpu_memory_mb":
                    peak_gpu_memory_mb,

                "model_state_dict":
                    model.state_dict(),

                "optimizer_state_dict":
                    optimizer.state_dict(),
            },
            final_path
        )

        # ====================================================
        # 保存实验摘要
        # ====================================================

        summary = {

            "baseline_depth":
                args.depth,

            "variant":
                args.variant,

            "n":
                n,

            "actual_depth":
                actual_depth,

            "seed":
                args.seed,

            "batch_size":
                args.batch_size,

            "max_iterations":
                max_iters,

            "parameters":
                total_params,

            "total_training_seconds":
                total_training_seconds,

            "peak_gpu_memory_mb":
                peak_gpu_memory_mb,

            "final_test_loss":
                final_test_loss,

            "final_test_accuracy":
                final_test_accuracy,

            "final_test_error":
                final_test_error,
        }

        with open(
            summary_path,
            "w"
        ) as f:

            json.dump(
                summary,
                f,
                indent=4
            )

        # ====================================================
        # 输出最终结果
        # ====================================================

        print("=" * 70)

        print("Training finished.")

        print(
            f"Variant: "
            f"{args.variant}"
        )

        print(
            f"Baseline depth: "
            f"{args.depth}"
        )

        print(
            f"n: "
            f"{n}"
        )

        print(
            f"Actual depth: "
            f"{actual_depth}"
        )

        print(
            f"Parameters: "
            f"{total_params:,}"
        )

        print(
            f"Total training time: "
            f"{total_training_seconds:.1f}s "
            f"({total_training_seconds / 60:.2f} min)"
        )

        print(
            f"Peak GPU memory: "
            f"{peak_gpu_memory_mb:.2f} MB"
        )

        if final_test_accuracy is not None:

            print(
                f"Final test accuracy: "
                f"{final_test_accuracy:.2f}%"
            )

            print(
                f"Final test error: "
                f"{final_test_error:.2f}%"
            )

        print(
            f"Final model: "
            f"{final_path}"
        )

        print(
            f"Log file: "
            f"{log_path}"
        )

        print(
            f"Summary file: "
            f"{summary_path}"
        )

        print("=" * 70)


if __name__ == "__main__":
    main()