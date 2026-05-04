import os
import torch
import torch.nn as nn

import dataprocess as dp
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
l1_lambda = 30
discriminator_updates = 1
generator_updates = 1
eval_interval = 5
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def train(mask_fn):
    # 当前使用的mask函数名字（用于日志和保存路径区分不同实验）
    mask_name = mask_fn.__name__

    # CSV记录的字段
    csv_fields = ["epoch", "D_loss", "G_loss", "FID", "SSIM"]

    # 初始化训练日志、CSV路径、模型保存目录
    logger, csv_path, save_dir = setup_training_run(
        BASE_DIR,
        "GAN_BCELoss",   # 当前实验名称
        mask_name,
        {
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "num_epochs": num_epochs,
            "num_workers": num_workers,
            "scale": scale,
            "l1_lambda": l1_lambda,
            "generator_updates": generator_updates,
            "discriminator_updates": discriminator_updates,
            "eval_interval": eval_interval,
        },
        csv_fields,
    )

    # 数据加载（返回训练/验证/测试集）
    train_loader, valid_loader, test_loader = dp.dataprocess(batch_size, num_workers, mask_fn, scale)

    # 判别器使用二分类损失（真假分类）
    criterion = nn.BCEWithLogitsLoss()

    # 初始化判别器和生成器
    D = Discriminator()
    G = Generator()
    D.to(device)
    G.to(device)

    # 优化器（GAN经典设置：betas=(0.5, 0.999)）
    optimizer_D = torch.optim.Adam(D.parameters(), lr=learning_rate, betas=(0.5, 0.999))
    optimizer_G = torch.optim.Adam(G.parameters(), lr=learning_rate, betas=(0.5, 0.999))

    # 用于保存最优模型（按FID指标）
    best_fid = float("inf")

    # ===================== 训练循环 =====================
    for epoch in range(num_epochs):
        fid = None
        ssim = None

        # 记录一个epoch内的平均loss
        d_loss_epoch = 0
        g_loss_epoch = 0
        d_step = 0
        g_step = 0

        # 设置为训练模式
        G.train()
        D.train()

        for i, (masked_image, mask, real_image) in enumerate(train_loader):
            # 数据搬到GPU
            masked_image = masked_image.to(device)
            mask = mask.to(device)
            real_image = real_image.to(device)

            cur_batch = masked_image.size(0)

            # 构造标签（真=1，假=0）
            real_labels = torch.ones(cur_batch, 1).to(device)
            fake_labels = torch.zeros(cur_batch, 1).to(device)

            # 判别器输入：图像 + mask（条件GAN）
            real_input = torch.cat([real_image, mask], dim=1)

            # ===================== 训练判别器 =====================
            for _ in range(discriminator_updates):
                # 生成假图（detach=True：不更新G）
                fake_images = fake_generate(G, masked_image, mask, detach=True)
                fake_input = torch.cat([fake_images, mask], dim=1)

                # 判别真实图像
                outputs = D(real_input)
                d_loss_real = criterion(outputs, real_labels)

                # 判别生成图像
                outputs = D(fake_input.detach())
                d_loss_fake = criterion(outputs, fake_labels)

                # 判别器总损失
                d_loss = d_loss_real + d_loss_fake

                d_loss_epoch += d_loss.item()
                d_step += 1

                optimizer_D.zero_grad()
                d_loss.backward()
                optimizer_D.step()

            # ===================== 训练生成器 =====================
            for _ in range(generator_updates):
                # 生成假图（detach=False：允许梯度回传到G）
                fake_images = fake_generate(G, masked_image, mask, detach=False)
                fake_input = torch.cat([fake_images, mask], dim=1)

                # 判别器对假图的输出
                outputs = D(fake_input)

                # L1重建损失（只在mask区域计算）
                l1_loss = torch.mean(torch.abs((1 - mask) * (fake_images - real_image)))
                # 1. 对抗损失（希望骗过判别器）
                g_adv_loss = criterion(outputs, real_labels)
                # 生成器损失：对抗损失 + L1重建损失（加权）
                g_loss = g_adv_loss + l1_loss * l1_lambda

                g_loss_epoch += g_loss.item()
                g_step += 1

                optimizer_G.zero_grad()
                g_loss.backward()
                optimizer_G.step()

        # 计算epoch平均loss
        d_loss_epoch /= d_step
        g_loss_epoch /= g_step

        # 记录日志
        log_epoch(logger, epoch, num_epochs, {"D": d_loss_epoch, "G": g_loss_epoch})
        print(f"Epoch [{epoch + 1}/{num_epochs}], d_loss: {d_loss_epoch:.4f}, g_loss: {g_loss_epoch:.4f}")

        # ===================== 验证与保存 =====================
        if (epoch + 1) % eval_interval == 0:
            G.eval()

            # 保存当前checkpoint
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

            # 如果当前模型更优，则保存为best
            if fid < best_fid:
                best_fid = fid

                save_checkpoint(
                    os.path.join(save_dir, "best_model.pth"),
                    G,
                    {"D": D},
                    {"optimizer_G": optimizer_G, "optimizer_D": optimizer_D},
                    epoch,
                )

                # 保存生成图像结果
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
