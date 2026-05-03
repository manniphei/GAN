"""
数据预处理模块，包含以下功能：
1. 数据预处理：对输入图像进行等比例缩放、中心裁剪、转为Tensor和归一化。
2. 遮挡处理：对输入图像进行遮挡，遮挡区域为矩形区域，大小为图像宽度的1/4和高度的1/4到1/2之间的随机区域。
3. 数据加载：继承自torchvision.datasets.CelebA，重写__getitem__方法，在返回图像和属性的基础上，增加了对图像进行遮挡处理.
4. 返回训练集、验证集和测试集的DataLoader。
"""
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets
from torchvision import transforms
import random
import numpy as np

def matrix_mask(img):
    """
    对输入图像进行遮挡，遮挡区域为矩形区域，大小为图像宽度的1/4和高度的1/4到1/2之间的随机区域。
    返回遮挡后的图像和遮挡掩码。
    """
    _, h, w = img.shape
    mask = torch.ones(1, h, w)
    h_start = random.randint(0, h // 2)
    w_start = random.randint(0, w // 2)
    h_end = h_start + random.randint(h // 4, h // 2)
    w_end = w_start + random.randint(w // 4, w // 2)
    mask[:, h_start:h_end, w_start:w_end] = 0

    return img * mask, mask

def random_mask(img, max_strokes=5):
    """
    不规则 brush mask（纯 numpy 实现）
    img: (C, H, W)
    """
    _, h, w = img.shape
    mask = np.ones((h, w), np.float32)

    for _ in range(random.randint(1, max_strokes)):

        x = random.randint(0, w - 1)
        y = random.randint(0, h - 1)

        for _ in range(random.randint(1, 5)):

            angle = random.uniform(0, 2 * np.pi)
            length = random.randint(10, 50)
            width = random.randint(5, 20)

            x_end = int(x + length * np.cos(angle))
            y_end = int(y + length * np.sin(angle))

            x_end = np.clip(x_end, 0, w - 1)
            y_end = np.clip(y_end, 0, h - 1)

            mask = draw_line(mask, x, y, x_end, y_end, width)

            x, y = x_end, y_end

    mask = torch.from_numpy(mask).unsqueeze(0)  # (1, H, W)

    return img * mask, mask

def draw_line(mask, x0, y0, x1, y1, width=3):
    """
    在mask上画一条“粗线”，用圆形膨胀模拟线宽
    mask: (H, W)
    """

    h, w = mask.shape

    # 线性采样点数
    num = max(abs(x1 - x0), abs(y1 - y0)) * 2
    num = int(max(num, 1))

    xs = np.linspace(x0, x1, num)
    ys = np.linspace(y0, y1, num)

    radius = width // 2

    for x, y in zip(xs, ys):
        x = int(x)
        y = int(y)

        # 在局部画一个“圆盘”模拟 brush width
        for i in range(-radius, radius + 1):
            for j in range(-radius, radius + 1):
                xi = x + i
                yj = y + j
                if 0 <= xi < w and 0 <= yj < h:
                    mask[yj, xi] = 0

    return mask

def dataprocess(batch_size, num_workers, mask_fn, scale=1.0):
    # 数据预处理：
    # 1. 等比例缩放，使短边=128
    # 2. 从中心裁剪为 128x128
    # 3. 转为 Tensor([0,255] -> [0,1])
    # 4. 归一化到 [-1,1]
    transform = transforms.Compose([
        transforms.Resize(128),
        transforms.CenterCrop(128),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])

    class MaskedCelebA(datasets.CelebA):
        """
        继承自 torchvision.datasets.CelebA，重写 __getitem__ 方法
        在返回图像和属性的基础上，增加了对图像进行遮挡处理，并返回遮挡后的图像和遮挡掩码。
        """
        def __getitem__(self, index):
            """
            重写 __getitem__ 方法，返回遮挡后的图像、遮挡掩码和原始图像。
            - 返回值: 遮挡后的图像、遮挡掩码和原始图像，形状分别为 (C, H, W)、(1, H, W) 和 (C, H, W)
            """
            img, attr = super().__getitem__(index)
            masked_img, mask = mask_fn(img)
            return masked_img, mask, img

    root = '/home/featurize/data'
    train_dataset = MaskedCelebA(root=root, split='train', transform=transform)
    test_dataset = MaskedCelebA(root=root, split='test', transform=transform)
    val_dataset = MaskedCelebA(root=root, split='valid', transform=transform)

    m = len(train_dataset)
    train_dataset, _ = random_split(train_dataset, [int(scale*m), m - int(scale*m)])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    valid_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_loader, valid_loader, test_loader