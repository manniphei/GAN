"""
工具函数模块，包含图像处理和生成相关的函数。
"""
import torch
import torch.nn.functional as F
import numpy as np
import random
def denorm(x):
    """
    反归一化函数，将输入的张量从 [-1, 1] 反归一化到 [0, 1]。
    """
    out = (x + 1) / 2
    # clamp函数将输出限制在0和1之间
    return out.clamp(0, 1)

def fake_generate(G, masked_image, mask, detach=True):
    """
    生成图像的函数，输入为遮挡后的图像和遮挡掩码，输出为生成的图像。
    """
    z = torch.cat([masked_image, mask], dim=1)
    if detach:
        fake_image = G(z).detach()
    else:
        fake_image = G(z)
    fake_image = fake_image * (1 - mask) + masked_image
    return fake_image

def get_bbox(mask):
    """
    从遮挡掩码中提取边界框，输入为遮挡掩码，输出为边界框的坐标列表。
    mask: (B,1,H,W)
    """
    bboxes = []
    for m in mask:
        # 找到mask中值为0的像素坐标，0表示被遮挡的区域
        coords = (m[0] == 0).nonzero(as_tuple=False)
        if coords.shape[0] == 0:
            # 没有洞（极端情况）
            bboxes.append((0,0,mask.size(2),mask.size(3)))
            continue
        y_min = coords[:,0].min().item()
        y_max = coords[:,0].max().item()
        x_min = coords[:,1].min().item()
        x_max = coords[:,1].max().item()
        bboxes.append((y_min, y_max, x_min, x_max))

    return bboxes


def crop_patch(images, bboxes, size=64):
    patches = []
    for img, (y1,y2,x1,x2) in zip(images, bboxes):
        patch = img[:, y1:y2, x1:x2]  # (C,h,w)
        # 防止太小
        if patch.shape[1] < 10 or patch.shape[2] < 10:
            patch = F.interpolate(img.unsqueeze(0), size=(size,size), mode='bilinear', align_corners=False)[0]
        else:
            patch = F.interpolate(patch.unsqueeze(0), size=(size,size), mode='bilinear', align_corners=False)[0]
        patches.append(patch)

    return torch.stack(patches)

def set_seed(seed):
    """
    设置随机种子以确保结果的可复现性。
    """
    torch.manual_seed(seed)                 # CPU
    torch.cuda.manual_seed(seed)            # 当前GPU
    torch.cuda.manual_seed_all(seed)        # 所有GPU

    np.random.seed(seed)                    # numpy
    random.seed(seed)                       # python自带随机

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

