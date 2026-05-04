import os

import torch

import dataprocess as dp
import loss
from model.discriminator_patch import Discriminator
from model.generator_base import Generator
from result_generate.FID_SSID import fid_ssim_evaluate
from result_generate.img_representation import generate_and_save_images
from train.training_recorder import append_csv_row, log_epoch, log_eval, save_checkpoint, setup_training_run
from utils import crop_patch, fake_generate, get_bbox, set_seed


random_speed = 456
set_seed(random_speed)
learning_rate = 0.0001
batch_size = 128
num_epochs = 100
num_workers = 8
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

scale = 0.1
gp_lambda = 10
l1_lambda = 10
fm_lambda = 5
discriminator_updates = 1
generator_updates = 2
eval_interval = 5
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def train(mask_fn):
    # mask函数名称（用于区分实验）
    mask_name = mask_fn.__name__

    # CSV记录字段（注意这里有两个判别器）
    csv_fields = ["epoch", "D_global_loss", "D_local_loss", "G_loss", "FID", "SSIM"]

    # 初始化日志系统、保存路径等
    logger, csv_path, save_dir = setup_training_run(
        BASE_DIR,
        "WGAN_UNET_Patch_doubleD",  # 双判别器实验
        mask_name,
        {
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "num_epochs": num_epochs,
            "num_workers": num_workers,
            "scale": scale,
            "gp_lambda": gp_lambda,      # 梯度惩罚
            "l1_lambda": l1_lambda,      # 像素级约束
            "fm_lambda": fm_lambda,      # 特征匹配
            "generator_updates": generator_updates,
            "discriminator_updates": discriminator_updates,
            "eval_interval": eval_interval,
        },
        csv_fields,
    )

    # 数据加载
    train_loader, valid_loader, test_loader = dp.dataprocess(batch_size, num_workers, mask_fn, scale)

    # 初始化：全局判别器 + 局部判别器 + 生成器
    D_global = Discriminator()   # 看整张图
    D_local = Discriminator()    # 只看mask区域
    G = Generator()

    D_global.to(device)
    D_local.to(device)
    G.to(device)

    # 三个优化器（两个D，一个G）
    optimizer_D_global = torch.optim.Adam(D_global.parameters(), lr=learning_rate, betas=(0.5, 0.999))
    optimizer_D_local = torch.optim.Adam(D_local.parameters(), lr=learning_rate, betas=(0.5, 0.999))
    optimizer_G = torch.optim.Adam(G.parameters(), lr=learning_rate, betas=(0.5, 0.999))

    best_fid = float("inf")

    # ===================== 训练循环 =====================
    for epoch in range(num_epochs):
        fid = None
        ssim = None

        # 统计loss
        d_global_loss_epoch = 0
        d_local_loss_epoch = 0
        g_loss_epoch = 0
        d_step = 0
        g_step = 0

        G.train()
        D_global.train()
        D_local.train()

        for i, (masked_image, mask, real_image) in enumerate(train_loader):
            masked_image = masked_image.to(device)
            mask = mask.to(device)
            real_image = real_image.to(device)

            # ===================== 构造全局 & 局部输入 =====================
            # 全局输入（整图）
            real_input_g = torch.cat([real_image, mask], dim=1)

            # 从mask中提取局部区域（bbox）
            bboxes = get_bbox(mask)

            # 裁剪局部patch
            mask_patches = crop_patch(mask, bboxes)
            real_patches = crop_patch(real_image, bboxes)

            # 局部输入（patch + mask）
            real_input_l = torch.cat([real_patches, mask_patches], dim=1)

            # ===================== 训练判别器 =====================
            for _ in range(discriminator_updates):
                # 生成假图（不更新G）
                fake_image = fake_generate(G, masked_image, mask, detach=True)

                # 全局输入
                fake_input_g = torch.cat([fake_image, mask], dim=1)

                # 局部patch
                fake_patches = crop_patch(fake_image, bboxes)
                fake_input_l = torch.cat([fake_patches, mask_patches], dim=1)

                # ---------- 全局判别器 ----------
                valid_real_g = D_global(real_input_g)
                d_loss_real_g = -torch.mean(valid_real_g)

                valid_fake_g = D_global(fake_input_g.detach())
                d_loss_fake_g = torch.mean(valid_fake_g)

                # 梯度惩罚
                gp_g = loss.gradient_penalty(D_global, real_input_g, fake_input_g.detach())

                d_loss_g = d_loss_real_g + d_loss_fake_g + gp_lambda * gp_g

                optimizer_D_global.zero_grad()
                d_loss_g.backward()
                optimizer_D_global.step()

                # ---------- 局部判别器 ----------
                valid_real_l = D_local(real_input_l)
                d_loss_real_l = -torch.mean(valid_real_l)

                valid_fake_l = D_local(fake_input_l.detach())
                d_loss_fake_l = torch.mean(valid_fake_l)

                gp_l = loss.gradient_penalty(D_local, real_input_l, fake_input_l.detach())

                d_loss_l = d_loss_real_l + d_loss_fake_l + gp_lambda * gp_l

                optimizer_D_local.zero_grad()
                d_loss_l.backward()
                optimizer_D_local.step()

                # 累加loss
                d_global_loss_epoch += d_loss_g.item()
                d_local_loss_epoch += d_loss_l.item()
                d_step += 1

            # ===================== 训练生成器 =====================
            for _ in range(generator_updates):
                fake_image = fake_generate(G, masked_image, mask, detach=False)

                # 全局
                fake_input_g = torch.cat([fake_image, mask], dim=1)

                # 局部
                fake_patches = crop_patch(fake_image, bboxes)
                fake_input_l = torch.cat([fake_patches, mask_patches], dim=1)

                # ---------- 全局对抗 + FM ----------
                validity_fake_g, fake_features_g = D_global(fake_input_g, return_features=True)

                with torch.no_grad():
                    _, real_features_g = D_global(real_input_g, return_features=True)

                g_loss_adv_g = -torch.mean(validity_fake_g)
                fm_loss_g = loss.criterion_feature_matching(real_features_g, fake_features_g)

                # ---------- 局部对抗 + FM ----------
                validity_fake_l, fake_features_l = D_local(fake_input_l, return_features=True)

                with torch.no_grad():
                    _, real_features_l = D_local(real_input_l, return_features=True)

                g_loss_adv_l = -torch.mean(validity_fake_l)
                fm_loss_l = loss.criterion_feature_matching(real_features_l, fake_features_l)

                # ---------- L1损失（全局 + 局部） ----------
                l1_loss_g = loss.l1_loss(fake_image, real_image, mask)
                # l1_loss_l = loss.l1_loss(fake_patches, real_patches, mask_patches)

                # ---------- 总损失 ----------
                # = 全局对抗 + 局部对抗
                # + L1约束（全局+局部）
                # + 特征匹配（全局+局部）
                g_loss = (
                    (g_loss_adv_g + 0.5 * g_loss_adv_l)
                    + l1_loss_g * l1_lambda
                    + (fm_loss_g + 0.1 * fm_loss_l) * fm_lambda
                )

                g_loss_epoch += g_loss.item()
                g_step += 1

                optimizer_G.zero_grad()
                g_loss.backward()
                optimizer_G.step()

        # ===================== 统计与日志 =====================
        d_global_loss_epoch /= d_step
        d_local_loss_epoch /= d_step
        g_loss_epoch /= g_step

        log_epoch(
            logger,
            epoch,
            num_epochs,
            {"D_global": d_global_loss_epoch, "D_local": d_local_loss_epoch, "G": g_loss_epoch},
        )

        print(
            f"Epoch [{epoch + 1}/{num_epochs}], "
            f"d_loss_g: {d_global_loss_epoch:.4f}, "
            f"d_loss_l: {d_local_loss_epoch:.4f}, "
            f"g_loss: {g_loss_epoch:.4f}"
        )

        # ===================== 验证与保存 =====================
        if (epoch + 1) % eval_interval == 0:
            G.eval()

            # 保存当前模型
            save_checkpoint(
                os.path.join(save_dir, f"model_epoch_{epoch}.pth"),
                G,
                {"D_global": D_global, "D_local": D_local},
                {
                    "optimizer_G": optimizer_G,
                    "optimizer_D_global": optimizer_D_global,
                    "optimizer_D_local": optimizer_D_local,
                },
                epoch,
            )

            # 评估指标
            fid, ssim = fid_ssim_evaluate(G, device, test_loader)
            log_eval(logger, epoch, fid, ssim)

            # 保存最佳模型
            if fid < best_fid:
                best_fid = fid

                save_checkpoint(
                    os.path.join(save_dir, "best_model.pth"),
                    G,
                    {"D_global": D_global, "D_local": D_local},
                    {
                        "optimizer_G": optimizer_G,
                        "optimizer_D_global": optimizer_D_global,
                        "optimizer_D_local": optimizer_D_local,
                    },
                    epoch,
                )

                # 保存生成图像
                image_dir = os.path.join(save_dir, f"epoch_{epoch}")
                generate_and_save_images(G, device, test_loader, save_dir=image_dir)

                logger.info("Model saved at epoch %s with FID: %.4f", epoch, fid)

        # ===================== 写入CSV =====================
        append_csv_row(
            csv_path,
            csv_fields,
            {
                "epoch": epoch,
                "D_global_loss": d_global_loss_epoch,
                "D_local_loss": d_local_loss_epoch,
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
