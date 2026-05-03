import torch.nn as nn

class Discriminator(nn.Module):
    """
    提取中间层特征的Discriminator，除了输出判别分数外，还返回每层卷积后的特征图，供Generator的损失函数使用。
    """
    def __init__(self):
        super(Discriminator, self).__init__()
        # 为了方便提取中间层，将网络拆分为多个块
        self.layer1 = nn.Sequential(
            nn.Conv2d(4, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2)
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2)
        )
        self.layer4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2)
        )
        self.final = nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=1)

    def forward(self, x, return_features=False):

        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)

        # 最后一层输出判别分数
        validity = self.final(f4)
        features = [f1, f2, f3, f4]

        if return_features:
            return validity, features
        else:
            return validity