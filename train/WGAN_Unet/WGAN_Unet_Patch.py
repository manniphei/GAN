import os
import logging
import csv
import torch
import dataprocess as dp
import loss
from result_generate.FID_SSID import fid_ssim_evaluate
from result_generate.img_representation import generate_and_save_images
from model.discriminator_patch import Discriminator
from model.generator_UNet import Generator
from utils import fake_generate, set_seed


random_speed = 456
set_seed(random_speed)
learning_rate = 0.0001
batch_size = 512
num_epochs = 80
num_workers = 6
scale = 0.1
l1_lambda = 20
fm_lambda = 10
gp_lambda = 10
discriminator_updates = 5
generator_updates = 1
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def train(mask_fn):
    mask_name = mask_fn.__name__
    save_dir = os.path.join(BASE_DIR, "model_save", mask_name)
    os.makedirs(save_dir, exist_ok=True)
    log_dir = os.path.join(BASE_DIR, "logs")
    os.makedirs(log_dir, exist_ok=True)
    csv_path = os.path.join(log_dir, f"{mask_name}.csv")
    log_path = os.path.join(log_dir, f"{mask_name}.log")

    logger = logging.getLogger(mask_name)
    logger.setLevel(logging.INFO)

    fh = logging.FileHandler(log_path)
    formatter = logging.Formatter("%(asctime)s - %(message)s")
    fh.setFormatter(formatter)

    if not logger.handlers:
        logger.addHandler(fh)
    logger.info(f"Training started with mask function: {mask_name}")
    logger.info(f"Hyperparameters: learning_rate={learning_rate}, batch_size={batch_size},"
                 f" num_epochs={num_epochs}, num_workers={num_workers}, scale={scale}, "
                 f"l1_lambda={l1_lambda}, fm_lambda={fm_lambda}, gp_lambda={gp_lambda}, "
                 f"generator_updates={generator_updates}, discriminator_updates={discriminator_updates}")

    train_loader, valid_loader, test_loader = dp.dataprocess(batch_size, num_workers, mask_fn, scale)

    D = Discriminator()
    G = Generator()
    D.to(device)
    G.to(device)
    optimizer_D = torch.optim.Adam(D.parameters(), lr=learning_rate, betas=(0.5, 0.999))
    optimizer_G = torch.optim.Adam(G.parameters(), lr=learning_rate, betas=(0.5, 0.999))


    best_fid = float("inf")
    for epoch in range(num_epochs):
        d_loss_epoch = 0
        g_loss_epoch = 0
        d_step = 0
        g_step = 0
        G.train()
        D.train()
        for i, (masked_image, mask, real_image) in enumerate(train_loader):
            masked_image = masked_image.to(device)
            mask = mask.to(device)
            real_image = real_image.to(device)
            real_input = torch.cat([real_image, mask], dim=1)
            # 训练Discriminator
            for _ in range(discriminator_updates):
                fake_image = fake_generate(G, masked_image, mask, detach=True)
                fake_input = torch.cat([fake_image, mask], dim=1)

                # 计算Discriminator对真实图像的损失
                validity_real = D(real_input)
                d_loss_real = - torch.mean(validity_real)
                # 计算Discriminator对生成图像的损失
                validity_fake = D(fake_input.detach())
                d_loss_fake = torch.mean(validity_fake)
                # 计算总的Discriminator损失并更新参数，加入梯度惩罚项
                gp = loss.gradient_penalty(D, real_input, fake_input.detach())
                d_loss = d_loss_real + d_loss_fake + gp_lambda * gp
                d_loss_epoch += d_loss.item()
                d_step += 1

                optimizer_D.zero_grad()
                d_loss.backward()
                optimizer_D.step()

            # 训练Generator
            for _ in range(generator_updates):
                fake_image = fake_generate(G, masked_image, mask, detach=False)
                fake_input = torch.cat([fake_image, mask], dim=1)

                validity_fake, fake_features = D(fake_input, return_features=True)
                with torch.no_grad():
                    _, real_features = D(real_input, return_features=True)
                g_loss_adv = -torch.mean(validity_fake)
                # 计算特征匹配损失
                fm_loss = loss.criterion_feature_matching(real_features, fake_features)
                # 计算L1损失
                l1_loss = loss.l1_loss(fake_image, real_image, mask)
                g_loss = g_loss_adv + l1_loss * l1_lambda + fm_loss * fm_lambda
                g_loss_epoch += g_loss.item()
                g_step += 1

                optimizer_G.zero_grad()
                g_loss.backward()
                optimizer_G.step()

        d_loss_epoch /= d_step
        g_loss_epoch /= g_step

        logger.info(
            f"Epoch [{epoch + 1}/{num_epochs}] | "
            f"D: {d_loss_epoch:.4f} | G: {g_loss_epoch:.4f}"
        )

        if epoch % 5 == 0:
            G.eval()
            # 保存模型
            save_path = os.path.join(save_dir, f"model_epoch_{epoch}.pth")
            torch.save({
                'G': G.state_dict(),
                'D': D.state_dict(),
                'optimizer_G': optimizer_G.state_dict(),
                'optimizer_D': optimizer_D.state_dict(),
                'epoch': epoch
            }, save_path)
            fid, ssim = fid_ssim_evaluate(G, device, test_loader)
            logger.info(f"[Eval] Epoch {epoch + 1} | FID={fid:.4f} | SSIM={ssim:.4f}")

            # 如果当前模型的FID更好，则保存为最佳模型
            if fid < best_fid:
                best_fid = fid
                save_path = os.path.join(save_dir, f"best_model.pth")
                torch.save({
                    'G': G.state_dict(),
                    'D': D.state_dict(),
                    'optimizer_G': optimizer_G.state_dict(),
                    'optimizer_D': optimizer_D.state_dict(),
                    'epoch': epoch
                }, save_path)
                generate_and_save_images(G, device, test_loader, save_dir, epoch)
                logger.info(f"Model saved at epoch {epoch} with FID: {fid:.4f}")
        file_exists = os.path.isfile(csv_path)
        # 将结果写入CSV文件
        with open(csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["epoch", "D_loss", "G_loss", "FID", "SSIM"])

            writer.writerow([epoch, d_loss_epoch, g_loss_epoch, fid if epoch % 5 == 0 else None, ssim if epoch % 5 == 0 else None])