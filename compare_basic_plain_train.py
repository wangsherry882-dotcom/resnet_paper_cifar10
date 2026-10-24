import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# 1. 路径设置
# ============================================================

# 这里改成你 all_results_comparison 文件夹实际所在的位置
BASE_DIR = "all_results_comparison/raw_results"

# 输出结果保存位置
OUTPUT_DIR = "all_results_comparison/02_basic_vs_plain"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 2. Basic 和 Plain 的日志文件
# ============================================================

# 注意：
# 20、32 层 Basic 原实验文件夹叫 resnet20_seed1 / resnet32_seed1
# 44、56、110 层叫 basic_resnetXX_seed1

basic_paths = {
    20: os.path.join(BASE_DIR, "resnet20_seed1", "training_log.csv"),
    32: os.path.join(BASE_DIR, "resnet32_seed1", "training_log.csv"),
    44: os.path.join(BASE_DIR, "basic_resnet44_seed1", "training_log.csv"),
    56: os.path.join(BASE_DIR, "basic_resnet56_seed1", "training_log.csv"),
    110: os.path.join(BASE_DIR, "basic_resnet110_seed1", "training_log.csv"),
}

plain_paths = {
    20: os.path.join(BASE_DIR, "plain_resnet20_seed1", "training_log.csv"),
    32: os.path.join(BASE_DIR, "plain_resnet32_seed1", "training_log.csv"),
    44: os.path.join(BASE_DIR, "plain_resnet44_seed1", "training_log.csv"),
    56: os.path.join(BASE_DIR, "plain_resnet56_seed1", "training_log.csv"),
    110: os.path.join(BASE_DIR, "plain_resnet110_seed1", "training_log.csv"),
}

depths = [20, 32, 44, 56, 110]


# ============================================================
# 3. 检查文件是否存在
# ============================================================

for depth in depths:
    if not os.path.exists(basic_paths[depth]):
        raise FileNotFoundError(
            f"找不到 Basic-{depth} 日志：{basic_paths[depth]}"
        )

    if not os.path.exists(plain_paths[depth]):
        raise FileNotFoundError(
            f"找不到 Plain-{depth} 日志：{plain_paths[depth]}"
        )

print("所有 training_log.csv 均已找到。")


# ============================================================
# 4. 读取数据
# ============================================================

basic_data = {}
plain_data = {}

for depth in depths:
    basic_data[depth] = pd.read_csv(basic_paths[depth])
    plain_data[depth] = pd.read_csv(plain_paths[depth])


# ============================================================
# 5. 提取最终训练结果
# ============================================================

summary = []

for depth in depths:

    basic_last = basic_data[depth].iloc[-1]
    plain_last = plain_data[depth].iloc[-1]

    summary.append({
        "depth": depth,

        "basic_train_loss": basic_last["train_loss"],
        "basic_train_accuracy": basic_last["train_accuracy"],
        "basic_train_error": basic_last["train_error"],

        "plain_train_loss": plain_last["train_loss"],
        "plain_train_accuracy": plain_last["train_accuracy"],
        "plain_train_error": plain_last["train_error"],

        "error_difference": (
            plain_last["train_error"]
            - basic_last["train_error"]
        )
    })

summary_df = pd.DataFrame(summary)

# 保存表格
summary_csv = os.path.join(
    OUTPUT_DIR,
    "basic_vs_plain_train_results.csv"
)

summary_df.to_csv(
    summary_csv,
    index=False,
    float_format="%.4f"
)

print("\n最终训练集结果：")
print(summary_df.to_string(index=False))


# ============================================================
# 6. 图1：不同深度最终训练误差对比
# ============================================================

x = np.arange(len(depths))
width = 0.35

basic_errors = summary_df["basic_train_error"]
plain_errors = summary_df["plain_train_error"]

plt.figure(figsize=(9, 6))

bars1 = plt.bar(
    x - width / 2,
    basic_errors,
    width,
    label="Basic"
)

bars2 = plt.bar(
    x + width / 2,
    plain_errors,
    width,
    label="Plain"
)

plt.xlabel("Network Depth")
plt.ylabel("Final Training Error (%)")
plt.xticks(x, depths)
plt.legend()

# 给柱子标数值
for bar in bars1:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.2f}",
        ha="center",
        va="bottom",
        fontsize=8
    )

for bar in bars2:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.2f}",
        ha="center",
        va="bottom",
        fontsize=8
    )

plt.tight_layout()

bar_path = os.path.join(
    OUTPUT_DIR,
    "basic_vs_plain_final_train_error.png"
)

plt.savefig(
    bar_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"\n已生成：{bar_path}")


# ============================================================
# 7. 图2：Basic 与 Plain 训练误差变化曲线
# ============================================================

fig, axes = plt.subplots(
    3,
    2,
    figsize=(12, 12)
)

axes = axes.flatten()

for i, depth in enumerate(depths):

    ax = axes[i]

    basic_df = basic_data[depth]
    plain_df = plain_data[depth]

    ax.plot(
        basic_df["iteration"],
        basic_df["train_error"],
        label="Basic",
        linewidth=1.8
    )

    ax.plot(
        plain_df["iteration"],
        plain_df["train_error"],
        label="Plain",
        linewidth=1.8
    )

    ax.set_title(f"{depth}-layer")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Training Error (%)")
    ax.legend()
    ax.grid(alpha=0.3)


# 删除最后一个空白子图
fig.delaxes(axes[-1])

plt.tight_layout()

curve_path = os.path.join(
    OUTPUT_DIR,
    "basic_vs_plain_train_error_curves.png"
)

plt.savefig(
    curve_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"已生成：{curve_path}")


# ============================================================
# 8. 图3：训练 Loss 曲线
# ============================================================

fig, axes = plt.subplots(
    3,
    2,
    figsize=(12, 12)
)

axes = axes.flatten()

for i, depth in enumerate(depths):

    ax = axes[i]

    basic_df = basic_data[depth]
    plain_df = plain_data[depth]

    ax.plot(
        basic_df["iteration"],
        basic_df["train_loss"],
        label="Basic",
        linewidth=1.8
    )

    ax.plot(
        plain_df["iteration"],
        plain_df["train_loss"],
        label="Plain",
        linewidth=1.8
    )

    ax.set_title(f"{depth}-layer")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Training Loss")
    ax.legend()
    ax.grid(alpha=0.3)


fig.delaxes(axes[-1])

plt.tight_layout()

loss_path = os.path.join(
    OUTPUT_DIR,
    "basic_vs_plain_train_loss_curves.png"
)

plt.savefig(
    loss_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print(f"已生成：{loss_path}")

print("\n全部完成。")
