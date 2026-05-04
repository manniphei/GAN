import os

import torch

import dataprocess as dp
import loss
from model.discriminator_base import Discriminator
from model.generator_deeper import Generator
from result_generate.FID_SSID import fid_ssim_evaluate
from result_generate.img_representation import generate_and_save_images
from train.training_recorder import append_csv_row, log_epoch, log_eval, save_checkpoint, setup_training_run
from utils import fake_generate, set_seed


random_speed = 456
set_seed(random_speed)
learning_rate = 0.0001
batch_size = 256
num_epochs = 100
num_workers = 8
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

scale = 0.1
gp_lambda = 10
l1_lambda = 30
discriminator_updates = 1
generator_updates = 1
eval_interval = 5
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def train(mask_fn):
    # 当前mask函数名称（用于区分实验）
    mask_name = mask_fn.__name__

    # CSV记录字段
    csv_fields = ["epoch", "D_loss", "G_loss", "FID", "SSIM"]

    # 初始化日志系统、CSV路径、模型保存路径
    logger, csv_path, save_dir = setup_training_run(
        BASE_DIR,
        "WGAN",   # 当前实验名称
        mask_name,
        {
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "num_epochs": num_epochs,
            "num_workers": num_workers,
            "scale": scale,
            "gp_lambda": gp_lambda,            # 梯度惩罚系数
            "l1_lambda": l1_lambda,            # 重建损失权重
            "generator_updates": generator_updates,
            "discriminator_updates": discriminator_updates,
            "eval_interval": eval_interval,
        },
        csv_fields,
    )

    # 数据加载（返回训练/验证/测试集）
    train_loader, valid_loader, test_loader = dp.dataprocess(batch_size, num_workers, mask_fn, scale)

    # 初始化判别器和生成器
    D = Discriminator()
    G = Generator()
    D.to(device)
    G.to(device)

    # WGAN通常仍使用Adam（配合特定beta）
    optimizer_D = torch.optim.Adam(D.parameters(), lr=learning_rate, betas=(0.5, 0.999))
    optimizer_G = torch.optim.Adam(G.parameters(), lr=learning_rate, betas=(0.5, 0.999))

    # 用于保存最优模型（按FID）
    best_fid = float("inf")

    # ===================== 训练循环 =====================
    for epoch in range(num_epochs):
        fid = None
        ssim = None

        # 用于统计一个epoch的平均loss
        d_loss_epoch = 0
        g_loss_epoch = 0
        d_step = 0
        g_step = 0

        # 设置为训练模式
        G.train()
        D.train()

        for i, (masked_image, mask, real_image) in enumerate(train_loader):
            # 数据搬到设备
            masked_image = masked_image.to(device)
            mask = mask.to(device)
            real_image = real_image.to(device)

            # 条件输入：图像 + mask
            real_input = torch.cat([real_image, mask], dim=1)

            # ===================== 训练判别器 =====================
            for _ in range(discriminator_updates):
                # 生成假图（detach=True：不更新生成器）
                fake_image = fake_generate(G, masked_image, mask, detach=True)
                fake_input = torch.cat([fake_image, mask], dim=1)

                # 判别真实样本（希望输出大）
                outputs = D(real_input)
                d_loss_real = -torch.mean(outputs)

                # 判别生成样本（希望输出小）
                outputs = D(fake_input.detach())
                d_loss_fake = torch.mean(outputs)

                # 梯度惩罚（WGAN-GP核心）
                gp = loss.gradient_penalty(D, real_input, fake_input.detach())

                # 判别器总损失
                # = E[D(fake)] - E[D(real)] + λ * GP
                d_loss = d_loss_real + d_loss_fake + gp_lambda * gp

                d_loss_epoch += d_loss.item()
                d_step += 1

                optimizer_D.zero_grad()
                d_loss.backward()
                optimizer_D.step()

            # ===================== 训练生成器 =====================
            for _ in range(generator_updates):
                # 生成假图（允许梯度回传）
                fake_image = fake_generate(G, masked_image, mask, detach=False)
                fake_input = torch.cat([fake_image, mask], dim=1)

                # 判别器对假图的评分（希望越大越好）
                outputs = D(fake_input)

                # L1重建损失（通常只在mask区域外或自定义区域）
                l1_loss = loss.l1_loss(fake_image, real_image, mask)

                # 生成器损失：
                # 1. 对抗项：让D(fake)尽可能大
                # 2. 重建项：保证图像内容合理
                g_loss = -torch.mean(outputs) + l1_loss * l1_lambda

                g_loss_epoch += g_loss.item()
                g_step += 1

                optimizer_G.zero_grad()
                g_loss.backward()
                optimizer_G.step()

        # 计算平均loss
        d_loss_epoch /= d_step
        g_loss_epoch /= g_step

        # 记录训练日志
        log_epoch(logger, epoch, num_epochs, {"D": d_loss_epoch, "G": g_loss_epoch})
        print(f"Epoch [{epoch + 1}/{num_epochs}], d_loss: {d_loss_epoch:.4f}, g_loss: {g_loss_epoch:.4f}")

        # ===================== 验证与模型保存 =====================
        if (epoch + 1) % eval_interval == 0:
            G.eval()

            # 保存当前模型
            save_checkpoint(
                os.path.join(save_dir, f"model_epoch_{epoch}.pth"),
                G,
                {"D": D},
                {"optimizer_G": optimizer_G, "optimizer_D": optimizer_D},
                epoch,
            )

            # 计算评价指标（FID + SSIM）
            fid, ssim = fid_ssim_evaluate(G, device, test_loader)
            log_eval(logger, epoch, fid, ssim)

            # 保存最佳模型（按FID）
            if fid < best_fid:
                best_fid = fid

                save_checkpoint(
                    os.path.join(save_dir, "best_model.pth"),
                    G,
                    {"D": D},
                    {"optimizer_G": optimizer_G, "optimizer_D": optimizer_D},
                    epoch,
                )

                # 保存生成结果图像
                image_dir = os.path.join(save_dir, f"epoch_{epoch}")
                generate_and_save_images(G, device, test_loader, save_dir=image_dir)

                logger.info("Model saved at epoch %s with FID: %.4f", epoch, fid)

        # ===================== 写入CSV =====================
        append_csv_row(
            csv_path,
            csv_fields,
            {
                "epoch": epoch,
                "D_loss": d_loss_epoch,
                "G_loss": g_loss_epoch,
                "FID": fid,
                "SSIM": ssim,
            },
        )

if __name__ == "__main__":
    # 训练不同mask类型的模型
    mask_functions = [dp.matrix_mask, dp.random_mask]
    for mask_fn in mask_functions:
        print(f"Start training with mask: {mask_fn.__name__}")
        train(mask_fn)