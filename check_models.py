import torch

from models.resnet_cifar import (
    resnet20,
    resnet32,
    resnet44,
    resnet56,
    resnet110,
)


models = {
    "ResNet-20": resnet20,
    "ResNet-32": resnet32,
    "ResNet-44": resnet44,
    "ResNet-56": resnet56,
    "ResNet-110": resnet110,
}


for name, build_model in models.items():

    model = build_model()

    # 统计模型中的所有可训练参数
    total_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    # 构造一张假的 CIFAR-10 图片：
    # batch_size=1, RGB=3, 32×32
    x = torch.randn(1, 3, 32, 32)

    # 不计算梯度，只检查前向传播
    with torch.no_grad():
        y = model(x)

    print("=" * 50)
    print(f"Model: {name}")
    print(f"n: {model.n}")
    print(f"Parameters: {total_params:,}")
    print(f"Parameters(M): {total_params / 1e6:.4f} M")
    print(f"Input shape: {tuple(x.shape)}")
    print(f"Output shape: {tuple(y.shape)}")