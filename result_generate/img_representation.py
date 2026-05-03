"""
生成并保存图像的脚本。对于测试集中的每个样本，生成一个包含三个部分的图像
左侧是输入的masked_image，中间是生成的fake_image，右侧是真实的real_image。
"""
import os
from torchvision.utils import save_image
import torch
from utils import denorm, fake_generate

def generate_and_save_images(G, device, test_loader, save_dir="results", max_images=100):
    os.makedirs(save_dir, exist_ok=True)
    img_id = 0

    with torch.no_grad():
        for masked_image, mask, real_image in test_loader:
            if img_id >= max_images:
                break

            masked_image = masked_image.to(device)
            mask = mask.to(device)
            fake_image = fake_generate(G, masked_image, mask)
            # 反归一化并转到CPU上
            fake_image = denorm(fake_image).cpu()
            masked_image = denorm(masked_image).cpu()
            real_image = denorm(real_image).cpu()

            cur_batch = masked_image.size(0)

            for i in range(cur_batch):
                if img_id >= max_images:

                    break

                # 拼接：左mask，中fake，右real
                combined = torch.cat([
                    masked_image[i],
                    fake_image[i],
                    real_image[i]
                ], dim=2)   # 在宽度方向拼接

                save_image(combined, f"{save_dir}/{img_id}.png")

                img_id += 1