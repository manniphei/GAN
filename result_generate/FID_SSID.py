import torch
from utils import denorm, fake_generate
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.ssim import StructuralSimilarityIndexMeasure


def fid_ssim_evaluate(G, device, test_loader, max_batches=None):
    """
    评估函数，计算生成图像的FID和SSIM指标。
    """
    fid = FrechetInceptionDistance(feature=2048).to(device)
    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

    ssim_total = 0
    count = 0
    with torch.no_grad():
        for batch_idx, (masked_image, mask, real_image) in enumerate(test_loader):
            if max_batches is not None and batch_idx >= max_batches:
                break

            masked_image = masked_image.to(device)
            mask = mask.to(device)
            real_image = real_image.to(device)

            fake_images = fake_generate(G, masked_image, mask)

            fake_images = denorm(fake_images)
            real_image = denorm(real_image)

            ssim = ssim_metric(fake_images, real_image)
            ssim_total += ssim.item()

            # 转成 uint8 (FID要求)
            fake_images = (fake_images * 255).to(torch.uint8)
            real_image = (real_image * 255).to(torch.uint8)

            fid.update(real_image, real=True)
            fid.update(fake_images, real=False)

            count += 1
    return fid.compute().item(), ssim_total / count
