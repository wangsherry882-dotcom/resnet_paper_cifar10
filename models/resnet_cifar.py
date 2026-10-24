import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. Shortcut Option A
# ============================================================

class OptionAShortcut(nn.Module):
    """
    CIFAR-10 ResNet 原论文中的 shortcut option A。

    当特征图尺寸和通道数不变时：
        直接使用 identity shortcut。

    当尺寸减半、通道数翻倍时：
        1. 通过 ::stride 对空间尺寸进行下采样；
        2. 在通道维度补 0；
        3. 不引入任何可训练参数。
    """

    def __init__(self, in_channels, out_channels, stride):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride

    def forward(self, x):

        # 情况1：
        # 空间尺寸和通道数都没有发生变化
        if self.stride == 1 and self.in_channels == self.out_channels:
            return x

        # ----------------------------------------------------
        # 空间尺寸下采样
        # 例如：
        # 32×32 -> 16×16
        # ----------------------------------------------------
        x = x[:, :, ::self.stride, ::self.stride]

        # ----------------------------------------------------
        # CIFAR ResNet 中：
        # 16 -> 32
        # 32 -> 64
        #
        # 因此需要给 shortcut 补 0，使通道数一致
        # ----------------------------------------------------
        channel_diff = self.out_channels - self.in_channels

        if channel_diff < 0:
            raise ValueError(
                "Option A shortcut does not support "
                "out_channels < in_channels."
            )

        pad_before = channel_diff // 2
        pad_after = channel_diff - pad_before

        # F.pad 参数：
        #
        # (W左, W右,
        #  H上, H下,
        #  C前, C后)
        x = F.pad(
            x,
            (0, 0, 0, 0, pad_before, pad_after),
            mode="constant",
            value=0
        )

        return x


# ============================================================
# 2. BasicBlock
#    原论文 CIFAR-10 ResNet 使用的残差块
# ============================================================

class BasicBlock(nn.Module):
    """
    原始 CIFAR-10 ResNet BasicBlock：

        Conv 3×3
            ↓
        BN
            ↓
        ReLU
            ↓
        Conv 3×3
            ↓
        BN
            ↓
        + shortcut
            ↓
        ReLU

    这是 baseline。
    """

    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        # ----------------------------------------------------
        # 第一个 3×3 卷积
        #
        # 每个 stage 的第一个 block：
        # stride 可能为 2，用于下采样
        # ----------------------------------------------------
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(out_channels)

        # ----------------------------------------------------
        # 第二个 3×3 卷积
        #
        # stride 始终为 1
        # ----------------------------------------------------
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False
        )

        self.bn2 = nn.BatchNorm2d(out_channels)

        # ----------------------------------------------------
        # 原论文 Option A shortcut
        # ----------------------------------------------------
        self.shortcut = OptionAShortcut(
            in_channels,
            out_channels,
            stride
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):

        # shortcut 分支
        identity = self.shortcut(x)

        # 主分支
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # ----------------------------------------------------
        # ResNet 最核心的一步：
        #
        # F(x) + x
        # ----------------------------------------------------
        out = out + identity

        out = self.relu(out)

        return out


# ============================================================
# 3. PlainBlock
#    实验1：取消残差连接
# ============================================================

class PlainBlock(nn.Module):
    """
    无残差连接的 PlainBlock。

    与 BasicBlock 保持完全相同的：

        3×3 Conv
        BN
        ReLU
        3×3 Conv
        BN

    唯一取消：

        F(x) + x

    结构：

        Conv 3×3
            ↓
        BN
            ↓
        ReLU
            ↓
        Conv 3×3
            ↓
        BN
            ↓
        ReLU

    用于验证 residual connection 的作用。
    """

    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False
        )

        self.bn2 = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):

        # ----------------------------------------------------
        # 注意：
        #
        # 这里没有：
        #
        # identity = self.shortcut(x)
        #
        # 也没有：
        #
        # out = out + identity
        #
        # 因此这是普通深层网络。
        # ----------------------------------------------------

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out = self.relu(out)

        return out


# ============================================================
# 4. BottleneckBlock
#    实验2：加入 Bottleneck
# ============================================================

class BottleneckBlock(nn.Module):
    """
    CIFAR-10 Bottleneck 扩展实验。

    在保持每个 stage 的 block 数量 n 不变的情况下，
    将原来的：

        3×3 -> 3×3

    替换为：

        1×1 -> 3×3 -> 1×1

    中间通道压缩为输出通道的 1/4。

    例如：

        64
         ↓
        1×1
         ↓
        16
         ↓
        3×3
         ↓
        16
         ↓
        1×1
         ↓
        64
         ↓
        + shortcut
         ↓
        ReLU

    目的：
        比较参数量、训练时间、显存和准确率。
    """

    expansion = 1

    def __init__(
        self,
        in_channels,
        out_channels,
        stride=1
    ):
        super().__init__()

        # ----------------------------------------------------
        # Bottleneck 压缩比例 = 4
        #
        # 16 -> 4
        # 32 -> 8
        # 64 -> 16
        # ----------------------------------------------------
        mid_channels = out_channels // 4

        if mid_channels < 1:
            raise ValueError(
                f"Invalid bottleneck width: {mid_channels}"
            )

        # ----------------------------------------------------
        # 1×1：
        # 压缩通道
        # ----------------------------------------------------
        self.conv1 = nn.Conv2d(
            in_channels,
            mid_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(mid_channels)

        # ----------------------------------------------------
        # 3×3：
        # 主要特征提取
        #
        # 如果需要下采样：
        # stride=2 在这里完成
        # ----------------------------------------------------
        self.conv2 = nn.Conv2d(
            mid_channels,
            mid_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False
        )

        self.bn2 = nn.BatchNorm2d(mid_channels)

        # ----------------------------------------------------
        # 1×1：
        # 恢复输出通道数
        # ----------------------------------------------------
        self.conv3 = nn.Conv2d(
            mid_channels,
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=False
        )

        self.bn3 = nn.BatchNorm2d(out_channels)

        # ----------------------------------------------------
        # 保留残差连接
        #
        # 所以 Bottleneck 实验验证的是：
        # "通道压缩结构"
        #
        # 而不是再次验证 residual connection
        # ----------------------------------------------------
        self.shortcut = OptionAShortcut(
            in_channels,
            out_channels,
            stride
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):

        identity = self.shortcut(x)

        # 1×1：压缩
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        # 3×3：特征提取
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        # 1×1：恢复通道
        out = self.conv3(out)
        out = self.bn3(out)

        # residual connection
        out = out + identity

        out = self.relu(out)

        return out


# ============================================================
# 5. CIFAR-10 ResNet
# ============================================================

class ResNetCIFAR(nn.Module):
    """
    CIFAR-10 ResNet。

    支持三种 block：

        variant="basic"
            原论文 BasicBlock

        variant="plain"
            去掉 residual connection

        variant="bottleneck"
            使用 1×1 -> 3×3 -> 1×1 Bottleneck


    ----------------------------------------------------------
    注意 depth 的含义
    ----------------------------------------------------------

    对于 basic / plain：

        depth = 6n + 2

    因此：

        20  -> n=3
        32  -> n=5
        44  -> n=7
        56  -> n=9
        110 -> n=18


    对于 bottleneck：

    我们仍然使用原 baseline depth 来确定 n。

    例如：

        --depth 44
            ↓
        n = 7
            ↓
        每个 stage 放 7 个 BottleneckBlock

    因为每个 BottleneckBlock 有 3 个卷积，
    所以它实际已经不是 44 层，而是：

        3 × 7 × 3 + 2 = 65 层

    同理：

        baseline 44  -> bottleneck actual depth 65
        baseline 56  -> bottleneck actual depth 83
        baseline 110 -> bottleneck actual depth 164
    """

    # --------------------------------------------------------
    # 原论文 CIFAR-10 网络：
    #
    # depth -> 每个 stage 的 block 数量 n
    # --------------------------------------------------------
    DEPTH_TO_N = {
        20: 3,
        32: 5,
        44: 7,
        56: 9,
        110: 18,
        1202: 200,
    }

    def __init__(
        self,
        depth,
        num_classes=10,
        variant="basic"
    ):
        super().__init__()

        # ----------------------------------------------------
        # 根据原论文网络名称确定 n
        # ----------------------------------------------------
        if depth not in self.DEPTH_TO_N:
            raise ValueError(
                f"Unsupported CIFAR ResNet depth: {depth}. "
                f"Supported depths are "
                f"{list(self.DEPTH_TO_N.keys())}."
            )

        n = self.DEPTH_TO_N[depth]

        # ----------------------------------------------------
        # 根据实验选择 block
        # ----------------------------------------------------
        if variant == "basic":

            block = BasicBlock

            actual_depth = 6 * n + 2

        elif variant == "plain":

            block = PlainBlock

            actual_depth = 6 * n + 2

        elif variant == "bottleneck":

            block = BottleneckBlock

            # 每个 Bottleneck 有 3 个卷积
            actual_depth = 9 * n + 2

        else:

            raise ValueError(
                f"Unknown variant: {variant}. "
                f"Choose from: "
                f"'basic', 'plain', 'bottleneck'."
            )

        # ----------------------------------------------------
        # 保存网络信息
        # ----------------------------------------------------
        self.depth = depth
        self.n = n
        self.variant = variant
        self.block = block
        self.actual_depth = actual_depth

        # ----------------------------------------------------
        # 输入通道
        # ----------------------------------------------------
        self.in_channels = 16

        # ====================================================
        # 第一层：
        #
        # CIFAR-10：
        #
        # 3 × 32 × 32
        #       ↓
        # 16 × 32 × 32
        # ====================================================

        self.conv1 = nn.Conv2d(
            3,
            16,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(16)

        self.relu = nn.ReLU(inplace=True)

        # ====================================================
        # Stage 1
        #
        # 32×32
        # 16 channels
        # ====================================================

        self.layer1 = self._make_layer(
            out_channels=16,
            num_blocks=n,
            first_stride=1
        )

        # ====================================================
        # Stage 2
        #
        # 16×16
        # 32 channels
        # ====================================================

        self.layer2 = self._make_layer(
            out_channels=32,
            num_blocks=n,
            first_stride=2
        )

        # ====================================================
        # Stage 3
        #
        # 8×8
        # 64 channels
        # ====================================================

        self.layer3 = self._make_layer(
            out_channels=64,
            num_blocks=n,
            first_stride=2
        )

        # ====================================================
        # Global Average Pooling
        #
        # 64 × 8 × 8
        #      ↓
        # 64 × 1 × 1
        # ====================================================

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # ====================================================
        # CIFAR-10：
        # 10 分类
        # ====================================================

        self.fc = nn.Linear(
            64,
            num_classes
        )

        # 权重初始化
        self._initialize_weights()

    # ========================================================
    # 构建 Stage
    # ========================================================

    def _make_layer(
        self,
        out_channels,
        num_blocks,
        first_stride
    ):

        layers = []

        # ----------------------------------------------------
        # Stage 的第一个 block
        #
        # Stage 2 / Stage 3：
        # first_stride = 2
        #
        # 完成：
        #
        # 空间尺寸减半
        # 通道数翻倍
        # ----------------------------------------------------
        layers.append(
            self.block(
                self.in_channels,
                out_channels,
                stride=first_stride
            )
        )

        # ----------------------------------------------------
        # 第一个 block 后，
        # 输入通道已经变成 out_channels
        # ----------------------------------------------------
        self.in_channels = out_channels

        # ----------------------------------------------------
        # Stage 剩余 blocks
        #
        # stride 全部为 1
        # ----------------------------------------------------
        for _ in range(1, num_blocks):

            layers.append(
                self.block(
                    self.in_channels,
                    out_channels,
                    stride=1
                )
            )

        return nn.Sequential(*layers)

    # ========================================================
    # 权重初始化
    # ========================================================

    def _initialize_weights(self):

        for m in self.modules():

            # Conv
            if isinstance(m, nn.Conv2d):

                nn.init.kaiming_normal_(
                    m.weight,
                    mode="fan_out",
                    nonlinearity="relu"
                )

            # BN
            elif isinstance(m, nn.BatchNorm2d):

                nn.init.constant_(
                    m.weight,
                    1
                )

                nn.init.constant_(
                    m.bias,
                    0
                )

            # FC
            elif isinstance(m, nn.Linear):

                nn.init.normal_(
                    m.weight,
                    0,
                    0.01
                )

                nn.init.constant_(
                    m.bias,
                    0
                )

    # ========================================================
    # Forward
    # ========================================================

    def forward(self, x):

        # ----------------------------------------------------
        # Initial Conv
        # ----------------------------------------------------
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        # ----------------------------------------------------
        # Three stages
        # ----------------------------------------------------
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)

        # ----------------------------------------------------
        # Global Average Pooling
        # ----------------------------------------------------
        out = self.avgpool(out)

        # ----------------------------------------------------
        # [B, 64, 1, 1]
        #       ↓
        # [B, 64]
        # ----------------------------------------------------
        out = torch.flatten(
            out,
            1
        )

        # ----------------------------------------------------
        # Classification
        # ----------------------------------------------------
        out = self.fc(out)

        return out


# ============================================================
# 6. Convenience functions
# ============================================================

def resnet20(
    num_classes=10,
    variant="basic"
):
    return ResNetCIFAR(
        depth=20,
        num_classes=num_classes,
        variant=variant
    )


def resnet32(
    num_classes=10,
    variant="basic"
):
    return ResNetCIFAR(
        depth=32,
        num_classes=num_classes,
        variant=variant
    )


def resnet44(
    num_classes=10,
    variant="basic"
):
    return ResNetCIFAR(
        depth=44,
        num_classes=num_classes,
        variant=variant
    )


def resnet56(
    num_classes=10,
    variant="basic"
):
    return ResNetCIFAR(
        depth=56,
        num_classes=num_classes,
        variant=variant
    )


def resnet110(
    num_classes=10,
    variant="basic"
):
    return ResNetCIFAR(
        depth=110,
        num_classes=num_classes,
        variant=variant
    )


def resnet1202(
    num_classes=10,
    variant="basic"
):
    return ResNetCIFAR(
        depth=1202,
        num_classes=num_classes,
        variant=variant
    )


# ============================================================
# 7. 简单测试
# ============================================================

if __name__ == "__main__":

    x = torch.randn(
        2,
        3,
        32,
        32
    )

    for depth in [44, 56, 110]:

        for variant in [
            "basic",
            "plain",
            "bottleneck"
        ]:

            model = ResNetCIFAR(
                depth=depth,
                num_classes=10,
                variant=variant
            )

            y = model(x)

            params = sum(
                p.numel()
                for p in model.parameters()
                if p.requires_grad
            )

            print(
                f"baseline_depth={depth:3d} | "
                f"variant={variant:10s} | "
                f"n={model.n:2d} | "
                f"actual_depth={model.actual_depth:3d} | "
                f"params={params:,} | "
                f"output={tuple(y.shape)}"
            )