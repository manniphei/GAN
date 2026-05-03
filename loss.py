"""
定义WGAN-GP的损失函数，包括判别器损失、生成器损失、梯度惩罚项和L1损失。
"""
import torch
def gradient_penalty(D, real, fake):
    """
    计算WGAN-GP中的梯度惩罚项，输入为Discriminator、真实图像和生成图像，输出为梯度惩罚项的值。
    """
    # 在真实图像和生成图像之间随机插值
    # shape: (batch_size, 1, 1, 1)，用于对整张图做同一比例插值
    alpha = torch.rand(real.size(0), 1, 1, 1).to(real.device)
    interpolates = alpha * real + (1 - alpha) * fake
    interpolates.requires_grad_(True)
    d_interpolates = D(interpolates)

    # 计算判别器输出对输入（interpolates）的梯度,输出shape为 (batch_size, C, H, W)
    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=torch.ones_like(d_interpolates),
        create_graph=True,
        retain_graph=True,
        only_inputs=True
    )[0]
    # 把每个样本的梯度拉平成一维向量,shape变为 (batch_size, C*H*W)
    gradients = gradients.view(gradients.size(0), -1)
    # 计算每个样本的梯度范数与1的差的平方，然后取平均作为梯度惩罚项
    gp = ((gradients.norm(2, dim=1) - 1) ** 2).mean()

    return gp


def l1_loss(fake_images, real_images, mask):
    """
    计算生成图像和真实图像之间的L1损失，输入为生成图像、真实图像和遮挡掩码，输出为L1损失的值。
    只计算mask区域的L1损失。
    """
    return torch.mean(torch.abs((1 - mask) * (fake_images - real_images)))

def criterion_feature_matching(real_features, fake_features):
    """
    计算特征匹配损失，输入为真实图像和生成图像在Discriminator中提取的特征列表。
    """
    loss = 0
    for real_feat, fake_feat in zip(real_features, fake_features):
        # 计算每一层特征的 L1 距离
        loss += torch.mean(torch.abs(real_feat - fake_feat))
    return loss