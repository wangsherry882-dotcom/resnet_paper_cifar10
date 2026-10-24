import os
import json
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from models.resnet_cifar import ResNetCIFAR


# ============================================================
# 基本路径
# ============================================================

LOG_ROOT = Path("logs")
OUT_DIR = Path("ablation_results")
OUT_DIR.mkdir(exist_ok=True)


# ============================================================
# 实验配置
# ============================================================

DEPTH_TO_N = {
    20: 3,
    32: 5,
    44: 7,
    56: 9,
    110: 18,
}

PLAIN_DEPTHS = [20, 32, 44, 56, 110]
BOTTLENECK_DEPTHS = [44, 56, 110]


# ============================================================
# 工具函数
# ============================================================

def read_training_log(folder):
    """
    读取一个实验目录下的 training_log.csv
    """
    path = LOG_ROOT / folder / "training_log.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"Cannot find: {path}"
        )

    return pd.read_csv(path)


def read_summary(folder):
    """
    新版实验存在 summary.json。
    旧版 baseline 没有时返回 None。
    """
    path = LOG_ROOT / folder / "summary.json"

    if not path.exists():
        return None

    with open(path, "r") as f:
        return json.load(f)


def final_metrics(folder):
    """
    获取最后一次测试结果。
    """
    df = read_training_log(folder)
    last = df.iloc[-1]

    return {
        "final_test_accuracy": float(last["test_accuracy"]),
        "final_test_error": float(last["test_error"]),
        "final_test_loss": float(last["test_loss"]),
        "final_train_accuracy": float(last["train_accuracy"]),
        "final_train_error": float(last["train_error"]),
        "final_train_loss": float(last["train_loss"]),
    }


def parameter_count(depth, variant):
    """
    直接根据当前模型定义统计可训练参数量。
    """
    model = ResNetCIFAR(
        depth=depth,
        num_classes=10,
        variant=variant
    )

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


def actual_depth(depth, variant):
    model = ResNetCIFAR(
        depth=depth,
        num_classes=10,
        variant=variant
    )

    return model.actual_depth


# ============================================================
# 1. Residual Connection 消融实验汇总
# ============================================================

residual_rows = []

for depth in PLAIN_DEPTHS:

    basic_folder = f"resnet{depth}_seed1"
    plain_folder = f"plain_resnet{depth}_seed1"

    basic = final_metrics(basic_folder)
    plain = final_metrics(plain_folder)

    plain_summary = read_summary(
        plain_folder
    )

    row = {
        "baseline_depth": depth,
        "n": DEPTH_TO_N[depth],

        "basic_actual_depth":
            actual_depth(depth, "basic"),

        "plain_actual_depth":
            actual_depth(depth, "plain"),

        "basic_parameters":
            parameter_count(depth, "basic"),

        "plain_parameters":
            parameter_count(depth, "plain"),

        "basic_test_accuracy":
            basic["final_test_accuracy"],

        "plain_test_accuracy":
            plain["final_test_accuracy"],

        "accuracy_change_plain_minus_basic":
            plain["final_test_accuracy"]
            - basic["final_test_accuracy"],

        "basic_test_error":
            basic["final_test_error"],

        "plain_test_error":
            plain["final_test_error"],

        "plain_training_seconds":
            (
                plain_summary.get(
                    "total_training_seconds"
                )
                if plain_summary
                else None
            ),

        "plain_peak_gpu_memory_mb":
            (
                plain_summary.get(
                    "peak_gpu_memory_mb"
                )
                if plain_summary
                else None
            ),
    }

    residual_rows.append(row)


residual_df = pd.DataFrame(
    residual_rows
)

residual_df.to_csv(
    OUT_DIR / "residual_ablation_summary.csv",
    index=False
)


# ============================================================
# 2. Residual：最终测试准确率曲线
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    residual_df["baseline_depth"],
    residual_df["basic_test_accuracy"],
    marker="o",
    label="Basic ResNet"
)

plt.plot(
    residual_df["baseline_depth"],
    residual_df["plain_test_accuracy"],
    marker="o",
    label="Plain Network"
)

plt.xlabel("Baseline network depth")
plt.ylabel("Final test accuracy (%)")
plt.xticks(PLAIN_DEPTHS)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUT_DIR /
    "residual_final_accuracy_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 3. Residual：准确率下降量
# ============================================================

plt.figure(figsize=(8, 5))

drops = (
    residual_df["basic_test_accuracy"]
    - residual_df["plain_test_accuracy"]
)

plt.bar(
    residual_df["baseline_depth"].astype(str),
    drops
)

plt.xlabel("Baseline network depth")
plt.ylabel("Accuracy drop after removing residual (%)")
plt.axhline(
    0,
    linewidth=1
)
plt.tight_layout()

plt.savefig(
    OUT_DIR /
    "residual_accuracy_drop.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 4. ResNet-110：
#    Basic vs Plain 测试误差变化
# ============================================================

basic110 = read_training_log(
    "resnet110_seed1"
)

plain110 = read_training_log(
    "plain_resnet110_seed1"
)

plt.figure(figsize=(8, 5))

plt.plot(
    basic110["iteration"],
    basic110["test_error"],
    label="Basic ResNet-110"
)

plt.plot(
    plain110["iteration"],
    plain110["test_error"],
    label="Plain-110"
)

plt.xlabel("Iteration")
plt.ylabel("Test error (%)")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUT_DIR /
    "resnet110_basic_vs_plain_test_error.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 5. ResNet-110：
#    Basic vs Plain 训练误差变化
# ============================================================

plt.figure(figsize=(8, 5))

plt.plot(
    basic110["iteration"],
    basic110["train_error"],
    label="Basic ResNet-110"
)

plt.plot(
    plain110["iteration"],
    plain110["train_error"],
    label="Plain-110"
)

plt.xlabel("Iteration")
plt.ylabel("Training error (%)")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUT_DIR /
    "resnet110_basic_vs_plain_train_error.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 6. Bottleneck 消融实验汇总
# ============================================================

bottleneck_rows = []

for depth in BOTTLENECK_DEPTHS:

    basic_folder = f"resnet{depth}_seed1"
    bottle_folder = (
        f"bottleneck_resnet{depth}_seed1"
    )

    basic = final_metrics(
        basic_folder
    )

    bottle = final_metrics(
        bottle_folder
    )

    bottle_summary = read_summary(
        bottle_folder
    )

    basic_params = parameter_count(
        depth,
        "basic"
    )

    bottle_params = parameter_count(
        depth,
        "bottleneck"
    )

    bottle_actual = actual_depth(
        depth,
        "bottleneck"
    )

    row = {
        "baseline_name":
            f"ResNet-{depth}",

        "n":
            DEPTH_TO_N[depth],

        "basic_actual_depth":
            depth,

        "bottleneck_actual_depth":
            bottle_actual,

        "basic_parameters":
            basic_params,

        "bottleneck_parameters":
            bottle_params,

        "parameter_reduction_percent":
            100.0
            * (
                basic_params
                - bottle_params
            )
            / basic_params,

        "basic_test_accuracy":
            basic["final_test_accuracy"],

        "bottleneck_test_accuracy":
            bottle["final_test_accuracy"],

        "accuracy_change_bottle_minus_basic":
            bottle["final_test_accuracy"]
            - basic["final_test_accuracy"],

        "bottleneck_training_seconds":
            (
                bottle_summary.get(
                    "total_training_seconds"
                )
                if bottle_summary
                else None
            ),

        "bottleneck_training_minutes":
            (
                bottle_summary.get(
                    "total_training_seconds"
                ) / 60.0
                if bottle_summary
                and bottle_summary.get(
                    "total_training_seconds"
                ) is not None
                else None
            ),

        "bottleneck_peak_gpu_memory_mb":
            (
                bottle_summary.get(
                    "peak_gpu_memory_mb"
                )
                if bottle_summary
                else None
            ),
    }

    bottleneck_rows.append(row)


bottleneck_df = pd.DataFrame(
    bottleneck_rows
)

bottleneck_df.to_csv(
    OUT_DIR /
    "bottleneck_ablation_summary.csv",
    index=False
)


# ============================================================
# 7. Basic vs Bottleneck 最终准确率
# ============================================================

labels = [
    f"n={n}"
    for n in bottleneck_df["n"]
]

x = range(
    len(labels)
)

width = 0.35

plt.figure(figsize=(8, 5))

plt.bar(
    [i - width / 2 for i in x],
    bottleneck_df["basic_test_accuracy"],
    width=width,
    label="Basic"
)

plt.bar(
    [i + width / 2 for i in x],
    bottleneck_df[
        "bottleneck_test_accuracy"
    ],
    width=width,
    label="Bottleneck"
)

plt.xticks(
    list(x),
    labels
)

plt.xlabel("Blocks per stage")
plt.ylabel("Final test accuracy (%)")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUT_DIR /
    "basic_vs_bottleneck_accuracy.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 8. Basic vs Bottleneck 参数量
# ============================================================

plt.figure(figsize=(8, 5))

plt.bar(
    [i - width / 2 for i in x],
    bottleneck_df["basic_parameters"],
    width=width,
    label="Basic"
)

plt.bar(
    [i + width / 2 for i in x],
    bottleneck_df[
        "bottleneck_parameters"
    ],
    width=width,
    label="Bottleneck"
)

plt.xticks(
    list(x),
    labels
)

plt.xlabel("Blocks per stage")
plt.ylabel("Trainable parameters")
plt.legend()
plt.tight_layout()

plt.savefig(
    OUT_DIR /
    "basic_vs_bottleneck_parameters.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 9. Bottleneck训练时间
#
# 注意：
# 原始Basic训练代码没有把总训练时间保存进CSV，
# 所以这里只展示Bottleneck本身的实测时间。
# ============================================================

if (
    bottleneck_df[
        "bottleneck_training_minutes"
    ].notna().all()
):

    plt.figure(figsize=(8, 5))

    plt.bar(
        labels,
        bottleneck_df[
            "bottleneck_training_minutes"
        ]
    )

    plt.xlabel("Blocks per stage")
    plt.ylabel("Training time (min)")
    plt.tight_layout()

    plt.savefig(
        OUT_DIR /
        "bottleneck_training_time.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 10. Bottleneck峰值显存
# ============================================================

if (
    bottleneck_df[
        "bottleneck_peak_gpu_memory_mb"
    ].notna().all()
):

    plt.figure(figsize=(8, 5))

    plt.bar(
        labels,
        bottleneck_df[
            "bottleneck_peak_gpu_memory_mb"
        ]
    )

    plt.xlabel("Blocks per stage")
    plt.ylabel("Peak GPU memory (MB)")
    plt.tight_layout()

    plt.savefig(
        OUT_DIR /
        "bottleneck_peak_gpu_memory.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 11. ResNet-110 原实验多seed统计
# ============================================================

seed_rows = []

for seed in [1, 2, 3, 4, 5]:

    folder = (
        f"resnet110_seed{seed}"
    )

    path = (
        LOG_ROOT /
        folder /
        "training_log.csv"
    )

    if not path.exists():
        continue

    metrics = final_metrics(
        folder
    )

    seed_rows.append(
        {
            "seed": seed,
            "test_accuracy":
                metrics[
                    "final_test_accuracy"
                ],
            "test_error":
                metrics[
                    "final_test_error"
                ],
        }
    )


if seed_rows:

    seed_df = pd.DataFrame(
        seed_rows
    )

    seed_df.to_csv(
        OUT_DIR /
        "resnet110_multiseed_results.csv",
        index=False
    )

    mean_acc = (
        seed_df[
            "test_accuracy"
        ].mean()
    )

    std_acc = (
        seed_df[
            "test_accuracy"
        ].std(ddof=1)
    )

    mean_err = (
        seed_df[
            "test_error"
        ].mean()
    )

    std_err = (
        seed_df[
            "test_error"
        ].std(ddof=1)
    )

    stats_df = pd.DataFrame(
        [{
            "runs": len(seed_df),
            "mean_test_accuracy":
                mean_acc,
            "std_test_accuracy":
                std_acc,
            "mean_test_error":
                mean_err,
            "std_test_error":
                std_err,
        }]
    )

    stats_df.to_csv(
        OUT_DIR /
        "resnet110_multiseed_statistics.csv",
        index=False
    )


# ============================================================
# 12. 输出终端汇总
# ============================================================

print("\n" + "=" * 70)
print("Residual connection ablation")
print("=" * 70)

print(
    residual_df[
        [
            "baseline_depth",
            "n",
            "basic_test_accuracy",
            "plain_test_accuracy",
            "accuracy_change_plain_minus_basic",
            "basic_parameters",
            "plain_parameters",
        ]
    ].to_string(
        index=False
    )
)


print("\n" + "=" * 70)
print("Bottleneck ablation")
print("=" * 70)

print(
    bottleneck_df[
        [
            "baseline_name",
            "n",
            "basic_actual_depth",
            "bottleneck_actual_depth",
            "basic_parameters",
            "bottleneck_parameters",
            "parameter_reduction_percent",
            "basic_test_accuracy",
            "bottleneck_test_accuracy",
            "accuracy_change_bottle_minus_basic",
            "bottleneck_training_minutes",
            "bottleneck_peak_gpu_memory_mb",
        ]
    ].to_string(
        index=False
    )
)


print("\n" + "=" * 70)
print(
    f"All results saved to: {OUT_DIR}"
)
print("=" * 70)
