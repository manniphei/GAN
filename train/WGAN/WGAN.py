import torch

import dataprocess as dp
import loss
from result_generate.FID_SSID import fid_ssim_evaluate
from result_generate.img_representation import generate_and_save_images
from model.discriminator_base import Discriminator
from model.generator_base import Generator
from utils import fake_generate, set_seed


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

    D = Discriminator()
    G = Generator()
    D.to(device)
    G.to(device)
    optimizer_D = torch.optim.Adam(D.parameters(), lr=learning_rate, betas=(0.5, 0.999))
    optimizer_G = torch.optim.Adam(G.parameters(), lr=learning_rate, betas=(0.5, 0.999))



    for epoch in range(num_epochs):
        for i, (masked_image, mask, real_image) in enumerate(train_loader):
            masked_image = masked_image.to(device)
            mask = mask.to(device)
            real_image = real_image.to(device)

            # 训练Discriminator
            real_input = torch.cat([real_image, mask], dim=1)
            fake_image = fake_generate(G, masked_image, mask, detach=True)
            fake_input = torch.cat([fake_image, mask], dim=1)
            for _ in range(1):
                # 计算Discriminator对真实图像的损失
                outputs = D(real_input)
                d_loss_real = - torch.mean(outputs)
                # 计算Discriminator对生成图像的损失
                outputs = D(fake_input.detach())
                d_loss_fake = torch.mean(outputs)
                # 计算总的Discriminator损失并更新参数，加入梯度惩罚项
                gp = loss.gradient_penalty(D, real_input, fake_input.detach())
                d_loss = d_loss_real + d_loss_fake + 10 * gp

                optimizer_D.zero_grad()
                d_loss.backward()
                optimizer_D.step()

            # 训练Generator
            fake_image = fake_generate(G, masked_image, mask, detach=False)
            fake_input = torch.cat([fake_image, mask], dim=1)
            for _ in range(2):
                outputs = D(fake_input)
                # 对mask区域L1_loss
                l1_loss = loss.l1_loss(fake_image, real_image, mask)
                g_loss = - torch.mean(outputs) + l1_loss * 30

                optimizer_G.zero_grad()
                g_loss.backward()
                optimizer_G.step()

        print(f'Epoch [{epoch + 1}/{num_epochs}], d_loss: {d_loss.item():.4f}, g_loss: {g_loss.item():.4f}')

    torch.save(G.state_dict(), "generator.pth")
    torch.save(D.state_dict(), "discriminator.pth")

    fid,ssim = fid_ssim_evaluate(G, device, test_loader)
    print("FID:", fid)
    print("Average SSIM:", ssim)
    generate_and_save_images(G, device, test_loader)







