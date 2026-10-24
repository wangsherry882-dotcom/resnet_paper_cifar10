import pandas as pd
import matplotlib.pyplot as plt

# =========================
# 1. 实验数据
# =========================

depths = [20, 32, 44, 56, 110]

# 原论文结果
paper_error = [8.75, 7.51, 7.17, 6.97, 6.43]

# 你的复现结果
# ResNet-110 这里使用 5 次实验平均值 6.40
reproduce_error = [8.65, 7.47, 7.00, 7.09, 6.40]

# ResNet-110 五次实验标准差
resnet110_std = 0.33


# =========================
# 2. 生成对比表
# =========================

df = pd.DataFrame({
    "Model": [
        "ResNet-20",
        "ResNet-32",
        "ResNet-44",
        "ResNet-56",
        "ResNet-110"
    ],
    "Paper Test Error (%)": [
        8.75,
        7.51,
        7.17,
        6.97,
        "6.61 ± 0.16"
    ],
    "Reproduction Test Error (%)": [
        8.65,
        7.47,
        7.00,
        7.09,
        "6.40 ± 0.33"
    ]
})

print("\n===== 原论文 vs 复现结果 =====")
print(df.to_string(index=False))

# 保存 CSV
df.to_csv(
    "resnet_cifar10_comparison.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n对比表已保存为：resnet_cifar10_comparison.csv")


# =========================
# 3. 绘制对比曲线
# =========================

plt.figure(figsize=(8, 5.5))

plt.plot(
    depths,
    paper_error,
    marker="o",
    linewidth=2,
    label="Original Paper"
)

plt.plot(
    depths,
    reproduce_error,
    marker="s",
    linewidth=2,
    label="Reproduction"
)

plt.xlabel("Network Depth")
plt.ylabel("Test Error (%)")
plt.title("CIFAR-10 ResNet Reproduction Results")

plt.xticks(depths)

plt.grid(
    True,
    linestyle="--",
    alpha=0.5
)

plt.legend()

plt.tight_layout()

# 保存图片
plt.savefig(
    "resnet_cifar10_comparison.png",
    dpi=300
)

print("曲线图已保存为：resnet_cifar10_comparison.png")

plt.show()