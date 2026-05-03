import torch.nn as nn
import torch
class Generator(nn.Module):
    """
    把卷积层改成 UNet 结构，增加跳跃连接（Skip Connections）来保留更多的细节信息，同时使用双线性插值上采样来避免棋盘效应。
    """
    def __init__(self):
        super(Generator, self).__init__()

        # Encoder (加深下采样，一直到 4x4)
        # 输入: 4 x 128 x 128
        self.e1 = nn.Sequential(nn.Conv2d(4, 64, 4, 2, 1),
                                nn.LeakyReLU(0.2))  # 输出: 64 x 64 x 64
        self.e2 = nn.Sequential(nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128),
                                nn.LeakyReLU(0.2))  # 输出: 32 x 32 x 128
        self.e3 = nn.Sequential(nn.Conv2d(128, 256, 4, 2, 1), nn.BatchNorm2d(256),
                                nn.LeakyReLU(0.2))  # 输出: 16 x 16 x 256
        self.e4 = nn.Sequential(nn.Conv2d(256, 512, 4, 2, 1), nn.BatchNorm2d(512),
                                nn.LeakyReLU(0.2))  # 输出: 8 x 8 x 512
        self.e5 = nn.Sequential(nn.Conv2d(512, 512, 4, 2, 1), nn.BatchNorm2d(512),
                                nn.LeakyReLU(0.2))  # 输出: 4 x 4 x 512

        # 统一使用双线性插值上采样，杜绝棋盘效应
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)

        # Decoder (上采样并与 Encoder 特征拼接)
        # 4x4 放大到 8x8，拼接 e4(512通道) -> 总通道 1024
        self.d1 = nn.Sequential(nn.Conv2d(1024, 512, 3, 1, 1), nn.BatchNorm2d(512), nn.ReLU())

        # 8x8 放大到 16x16，拼接 e3(256通道) -> 总通道 768
        self.d2 = nn.Sequential(nn.Conv2d(768, 256, 3, 1, 1), nn.BatchNorm2d(256), nn.ReLU())

        # 16x16 放大到 32x32，拼接 e2(128通道) -> 总通道 384
        self.d3 = nn.Sequential(nn.Conv2d(384, 128, 3, 1, 1), nn.BatchNorm2d(128), nn.ReLU())

        # 32x32 放大到 64x64，拼接 e1(64通道) -> 总通道 192
        self.d4 = nn.Sequential(nn.Conv2d(192, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.ReLU())

        # 64x64 放大到 128x128，最后一层不需要拼接输入图像（因为输入大部分是黑的，会干扰生成）
        self.d5 = nn.Sequential(nn.Conv2d(64, 3, 3, 1, 1), nn.Tanh())

    def forward(self, x):
        # 编码
        x1 = self.e1(x)
        x2 = self.e2(x1)
        x3 = self.e3(x2)
        x4 = self.e4(x3)
        x5 = self.e5(x4)

        # 解码与跳跃连接 (Skip Connections)
        y1 = self.d1(torch.cat([self.up(x5), x4], dim=1))
        y2 = self.d2(torch.cat([self.up(y1), x3], dim=1))
        y3 = self.d3(torch.cat([self.up(y2), x2], dim=1))
        y4 = self.d4(torch.cat([self.up(y3), x1], dim=1))
        y5 = self.d5(self.up(y4))

        return y5