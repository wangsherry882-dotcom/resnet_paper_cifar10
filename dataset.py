import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


class SubtractMeanImage:
    """
    从每张 CIFAR-10 图片中减去训练集计算得到的
    3×32×32 per-pixel mean image。
    """

    def __init__(self, mean_path):
        self.mean_image = torch.load(
            mean_path,
            map_location="cpu"
        )

    def __call__(self, tensor):
        return tensor - self.mean_image


def get_dataloaders(
    data_root="data",
    mean_path="data/cifar10_mean.pt",
    batch_size=128,
    num_workers=4
):
    # -------------------------
    # 训练集数据增强
    # -------------------------
    train_transform = transforms.Compose([
        transforms.RandomCrop(
            32,
            padding=4
        ),

        transforms.RandomHorizontalFlip(),

        transforms.ToTensor(),

        SubtractMeanImage(mean_path)
    ])

    # -------------------------
    # 测试集
    # 不进行随机裁剪或随机翻转
    # -------------------------
    test_transform = transforms.Compose([
        transforms.ToTensor(),

        SubtractMeanImage(mean_path)
    ])

    train_set = datasets.CIFAR10(
        root=data_root,
        train=True,
        download=False,
        transform=train_transform
    )

    test_set = datasets.CIFAR10(
        root=data_root,
        train=False,
        download=False,
        transform=test_transform
    )

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, test_loader