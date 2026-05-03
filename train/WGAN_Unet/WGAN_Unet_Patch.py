import os

import torch

import dataprocess as dp
import loss
from model.discriminator_patch import Discriminator
from model.generator_UNet import Generator
from result_generate.FID_SSID import fid_ssim_evaluate
from result_generate.img_representation import generate_and_save_images
from train.training_recorder import append_csv_row, log_epoch, log_eval, save_checkpoint, setup_training_run
from utils import fake_generate, set_seed


random_speed = 456
set_seed(random_speed)
learning_rate = 0.0001
batch_size = 128
num_epochs = 100
num_workers = 8
scale = 0.1
l1_lambda = 10
fm_lambda = 5
gp_lambda = 10
discriminator_updates = 1
generator_updates = 1
eval_interval = 5
eval_max_batches = 8
print_interval = 10
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def train(mask_fn):
    # 当前mask函数名称（用于区分不同实验）
    mask_name = mask_fn.__name__

    # CSV记录字段
    csv_fields = ["epoch", "D_loss", "G_loss", "FID", "SSIM"]

    # 初始化日志、CSV路径、模型保存路径
    logger, csv_path, save_dir = setup_training_run(
        BASE_DIR,
        "WGAN_Unet_Patch",  # 实验名称（U-Net + PatchGAN + WGAN-GP）
        mask_name,
        {
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "num_epochs": num_epochs,
            "num_workers": num_workers,
            "scale": scale,
            "l1_lambda": l1_lambda,     # L1重建损失权重
            "fm_lambda": fm_lambda,     # 特征匹配损失权重
            "gp_lambda": gp_lambda,     # 梯度惩罚权重
            "generator_updates": generator_updates,
            "discriminator_updates": discriminator_updates,
            "eval_interval": eval_interval,
            "eval_max_batches": eval_max_batches,
            "print_interval": print_interval,
        },
        csv_fields,
    )

    # 数据加载
    train_loader, valid_loader, test_loader = dp.dataprocess(batch_size, num_workers, mask_fn, scale)
    print(
        f"[{mask_name}] device={device}, train_batches={len(train_loader)}, "
        f"test_batches={len(test_loader)}, batch_size={batch_size}"
    )

    # 初始化判别器（PatchGAN）和生成器（U-Net）
    D = Discriminator()
    G = Generator()
    D.to(device)
    G.to(device)

    # 优化器（WGAN常用Adam参数）
    optimizer_D = torch.optim.Adam(D.parameters(), lr=learning_rate, betas=(0.5, 0.999))
    optimizer_G = torch.optim.Adam(G.parameters(), lr=learning_rate, betas=(0.5, 0.999))

    # 记录最优FID
    best_fid = float("inf")

    # ===================== 训练循环 =====================
    for epoch in range(num_epochs):
        fid = None
        ssim = None

        # 用于统计平均loss
        d_loss_epoch = 0
        g_loss_epoch = 0
        d_step = 0
        g_step = 0

        G.train()
        D.train()

        for i, (masked_image, mask, real_image) in enumerate(train_loader):
            # 数据搬到设备
            masked_image = masked_image.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            real_image = real_image.to(device, non_blocking=True)

            # 条件输入（图像 + mask）
            real_input = torch.cat([real_image, mask], dim=1)

            # ===================== 训练判别器 =====================
            for _ in range(discriminator_updates):
                # 生成假图（不更新G）
                fake_image = fake_generate(G, masked_image, mask, detach=True)
                fake_input = torch.cat([fake_image, mask], dim=1)

                # 判别真实样本（希望输出大）
                validity_real = D(real_input)
                d_loss_real = -torch.mean(validity_real)

                # 判别假样本（希望输出小）
                validity_fake = D(fake_input.detach())
                d_loss_fake = torch.mean(validity_fake)

                # 梯度惩罚（保证1-Lipschitz）
                gp = loss.gradient_penalty(D, real_input, fake_input.detach())

                # 判别器总损失
                d_loss = d_loss_real + d_loss_fake + gp_lambda * gp

                d_loss_epoch += d_loss.item()
                d_step += 1

                optimizer_D.zero_grad(set_to_none=True)
                d_loss.backward()
                optimizer_D.step()

            # ===================== 训练生成器 =====================
            for _ in range(generator_updates):
                # 生成假图（允许梯度回传）
                fake_image = fake_generate(G, masked_image, mask, detach=False)
                fake_input = torch.cat([fake_image, mask], dim=1)

                # 判别器输出 + 中间特征（用于Feature Matching）
                validity_fake, fake_features = D(fake_input, return_features=True)

                # 真实特征（不参与梯度）
                with torch.no_grad():
                    _, real_features = D(real_input, return_features=True)

                # 对抗损失（让D(fake)尽可能大）
                g_loss_adv = -torch.mean(validity_fake)

                # 特征匹配损失（让生成图在“判别器特征空间”接近真实图）
                fm_loss = loss.criterion_feature_matching(real_features, fake_features)

                # L1重建损失（约束像素级一致性）
                l1_loss = loss.l1_loss(fake_image, real_image, mask)

                # 生成器总损失（3部分）
                g_loss = g_loss_adv + l1_loss * l1_lambda + fm_loss * fm_lambda

                g_loss_epoch += g_loss.item()
                g_step += 1

                optimizer_G.zero_grad(set_to_none=True)
                g_loss.backward()
                optimizer_G.step()

            if (i + 1) % print_interval == 0 or (i + 1) == len(train_loader):
                print(
                    f"[{mask_name}] Epoch {epoch + 1}/{num_epochs} "
                    f"Batch {i + 1}/{len(train_loader)} | "
                    f"D: {d_loss_epoch / max(d_step, 1):.4f} | "
                    f"G: {g_loss_epoch / max(g_step, 1):.4f}"
                )

        # 计算epoch平均loss
        d_loss_epoch /= d_step
        g_loss_epoch /= g_step

        # 记录训练日志
        log_epoch(logger, epoch, num_epochs, {"D": d_loss_epoch, "G": g_loss_epoch})
        print(f"[{mask_name}] Epoch {epoch + 1}/{num_epochs} done | D: {d_loss_epoch:.4f} | G: {g_loss_epoch:.4f}")

        # ===================== 验证与保存 =====================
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

            # 计算指标（FID + SSIM）
            fid, ssim = fid_ssim_evaluate(G, device, test_loader, max_batches=eval_max_batches)
            log_eval(logger, epoch, fid, ssim)

            # 保存最优模型
            if fid < best_fid:
                best_fid = fid

                save_checkpoint(
                    os.path.join(save_dir, "best_model.pth"),
                    G,
                    {"D": D},
                    {"optimizer_G": optimizer_G, "optimizer_D": optimizer_D},
                    epoch,
                )

                # 保存生成结果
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
