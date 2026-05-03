import torch.nn as nn
class Discriminator(nn.Module):
    """
    输入：遮挡后的图像和遮挡掩码，形状为 (4, H, W)，其中4通道分别为RGB和掩码
    输出：一个标量，表示输入图像的真实性
    """
    def __init__(self):
        """
        三层卷积层，每层卷积后接BatchNorm和LeakyReLU，最后通过全局平均池化和全连接层输出一个标量。
        """
        super(Discriminator, self).__init__()
        self.model = nn.Sequential(
            nn.Conv2d(4, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 1),
        )

    def forward(self, x):
        output = self.model(x)
        return output