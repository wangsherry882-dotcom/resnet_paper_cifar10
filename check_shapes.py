import torch
from models.resnet_cifar import resnet20


model = resnet20()
model.eval()

# 模拟一张 CIFAR-10 图片
x = torch.randn(1, 3, 32, 32)

print("Input:     ", tuple(x.shape))

with torch.no_grad():

    # 第一层卷积
    x = model.conv1(x)
    x = model.bn1(x)
    x = model.relu(x)

    print("After conv1:", tuple(x.shape))

    # Stage 1
    x = model.layer1(x)
    print("After layer1:", tuple(x.shape))

    # Stage 2
    x = model.layer2(x)
    print("After layer2:", tuple(x.shape))

    # Stage 3
    x = model.layer3(x)
    print("After layer3:", tuple(x.shape))

    # Global Average Pooling
    x = model.avgpool(x)
    print("After avgpool:", tuple(x.shape))

    # 展平
    x = torch.flatten(x, 1)
    print("After flatten:", tuple(x.shape))

    # 全连接分类
    x = model.fc(x)
    print("After fc:    ", tuple(x.shape))