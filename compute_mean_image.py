import numpy as np
import torch
from torchvision.datasets import CIFAR10


# 读取 CIFAR-10 训练集
train_set = CIFAR10(
    root="data",
    train=True,
    download=False
)

# torchvision 中原始数据的形状：
# (50000, 32, 32, 3)
images = train_set.data

print("Raw training data shape:", images.shape)

# 对 50000 张训练图片求逐像素平均
# 得到 (32, 32, 3)
mean_image = np.mean(
    images,
    axis=0,
    dtype=np.float64
)

# 将像素从 [0,255] 转换到 [0,1]
mean_image = mean_image / 255.0

# numpy:
# (32, 32, 3)
#
# 转成 PyTorch 常用格式：
# (3, 32, 32)
mean_image = torch.from_numpy(
    mean_image.astype(np.float32)
).permute(2, 0, 1).contiguous()

print("Mean image shape:", tuple(mean_image.shape))

# 顺便打印三个通道的整体平均值，方便检查
channel_mean = mean_image.mean(dim=(1, 2))

print("R mean:", channel_mean[0].item())
print("G mean:", channel_mean[1].item())
print("B mean:", channel_mean[2].item())

# 保存，后面训练和测试都使用同一张 mean image
torch.save(
    mean_image,
    "data/cifar10_mean.pt"
)

print("Saved to: data/cifar10_mean.pt")