import torch

import dataprocess as dp
import loss
from result_generate.FID_SSID import fid_ssim_evaluate
from result_generate.img_representation import generate_and_save_images
from model.discriminator_base import Discriminator
from model.generator_base import Generator
from utils import fake_generate, get_bbox, crop_patch, set_seed


random_speed = 456
set_seed(random_speed)
learning_rate = 0.0001
batch_size = 512
num_epochs = 80
num_workers = 6
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

scale = 0.1
def train(mask_fn):
    train_loader, valid_loader, test_loader = dp.dataprocess(batch_size, num_workers, mask_fn, scale)

    D_glbal = Discriminator()
    D_local = Discriminator()
    G = Generator()
    D_glbal.to(device)
    D_local.to(device)
    G.to(device)
    optimizer_D_global = torch.optim.Adam(D_glbal.parameters(), lr=learning_rate, betas=(0.5, 0.999))
    optimizer_D_local = torch.optim.Adam(D_local.parameters(), lr=learning_rate, betas=(0.5, 0.999))
    optimizer_G = torch.optim.Adam(G.parameters(), lr=learning_rate, betas=(0.5, 0.999))



    for epoch in range(num_epochs):
        for i, (masked_image, mask, real_image) in enumerate(train_loader):
            masked_image = masked_image.to(device)
            mask = mask.to(device)
            real_image = real_image.to(device)

            real_input_g = torch.cat([real_image, mask], dim=1)
            bboxes = get_bbox(mask)
            mask_patches = crop_patch(mask, bboxes)  # (B,1,64,64)
            real_patches = crop_patch(real_image, bboxes)
            real_input_l = torch.cat([real_patches, mask_patches], dim=1)
            # 训练Discriminator
            for _ in range(1):
                fake_image = fake_generate(G, masked_image, mask, detach=True)
                fake_input_g = torch.cat([fake_image, mask], dim=1)
                # 计算边界框和裁剪局部图像
                fake_patches = crop_patch(fake_image, bboxes)
                fake_input_l = torch.cat([fake_patches, mask_patches], dim=1)
                # === 计算全局判别器的损失 ===
                # 计算Discriminator对真实图像的损失
                valid_real_g = D_glbal(real_input_g)
                d_loss_real_g = - torch.mean(valid_real_g)
                # 计算Discriminator对生成图像的损失
                valid_fake_g = D_glbal(fake_input_g.detach())
                d_loss_fake_g = torch.mean(valid_fake_g)
                gp_g = loss.gradient_penalty(D_glbal, real_input_g, fake_input_g.detach())
                d_loss_g = d_loss_real_g + d_loss_fake_g + 10 * gp_g

                optimizer_D_global.zero_grad()
                d_loss_g.backward()
                optimizer_D_global.step()

                # === 计算局部判别器的损失 ===
                valid_real_l = D_local(real_input_l)
                d_loss_real_l = - torch.mean(valid_real_l)
                valid_fake_l = D_local(fake_input_l.detach())
                d_loss_fake_l = torch.mean(valid_fake_l)
                gp_l = loss.gradient_penalty(D_local, real_input_l, fake_input_l.detach())
                d_loss_l = d_loss_real_l + d_loss_fake_l + 10 * gp_l

                d_loss = d_loss_g + d_loss_l

                optimizer_D_local.zero_grad()
                d_loss_l.backward()
                optimizer_D_local.step()


            # 训练Generator
            for _ in range(2):
                fake_image = fake_generate(G, masked_image, mask, detach=False)
                fake_input_g = torch.cat([fake_image, mask], dim=1)
                fake_patches = crop_patch(fake_image, bboxes)
                fake_input_l = torch.cat([fake_patches, mask_patches], dim=1)
                # === 计算全局判别器的损失 ===
                validity_fake_g, fake_features_g = D_glbal(fake_input_g, return_features=True)
                with torch.no_grad():
                    _, real_features_g = D_glbal(real_input_g, return_features=True)
                g_loss_adv_g = -torch.mean(validity_fake_g)
                # 计算特征匹配损失
                fm_loss_g = loss.criterion_feature_matching(real_features_g, fake_features_g)
                # === 计算局部判别器的损失 ===
                validity_fake_l, fake_features_l = D_local(fake_input_l, return_features=True)
                with torch.no_grad():
                    _, real_features_l = D_local(real_input_l, return_features=True)
                g_loss_adv_l = -torch.mean(validity_fake_l)
                # 计算特征匹配损失
                fm_loss_l = loss.criterion_feature_matching(real_features_l, fake_features_l)

                # 计算L1损失
                l1_loss_g = loss.l1_loss(fake_image, real_image, mask)
                l1_loss_l = loss.l1_loss(fake_patches, real_patches, mask_patches)

                g_loss = (g_loss_adv_g + g_loss_adv_l) + (l1_loss_g + l1_loss_l) * 20 + (fm_loss_g + fm_loss_l) * 10

                optimizer_G.zero_grad()
                g_loss.backward()
                optimizer_G.step()

        print(f'Epoch [{epoch + 1}/{num_epochs}], d_loss_g: {d_loss_g.item()}, d_loss_l: {d_loss_l.item()}, g_loss: {g_loss.item():.4f}')

    torch.save(G.state_dict(), "generator.pth")
    torch.save(D_glbal.state_dict(), "discriminator.pth")

    fid,ssim = fid_ssim_evaluate(G, device, test_loader)
    print("FID:", fid)
    print("Average SSIM:", ssim)
    generate_and_save_images(G, device, test_loader)