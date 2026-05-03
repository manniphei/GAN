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
batch_size = 512
num_epochs = 80
num_workers = 6
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

scale = 0.1
gp_lambda = 10
l1_lambda = 20
fm_lambda = 10
discriminator_updates = 1
generator_updates = 2
eval_interval = 5
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def train(mask_fn):
    mask_name = mask_fn.__name__
    csv_fields = ["epoch", "D_global_loss", "D_local_loss", "G_loss", "FID", "SSIM"]
    logger, csv_path, save_dir = setup_training_run(
        BASE_DIR,
        "WGAN_UNET_Patch_doubleD",
        mask_name,
        {
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "num_epochs": num_epochs,
            "num_workers": num_workers,
            "scale": scale,
            "gp_lambda": gp_lambda,
            "l1_lambda": l1_lambda,
            "fm_lambda": fm_lambda,
            "generator_updates": generator_updates,
            "discriminator_updates": discriminator_updates,
            "eval_interval": eval_interval,
        },
        csv_fields,
    )
    train_loader, valid_loader, test_loader = dp.dataprocess(batch_size, num_workers, mask_fn, scale)

    D_global = Discriminator()
    D_local = Discriminator()
    G = Generator()
    D_global.to(device)
    D_local.to(device)
    G.to(device)
    optimizer_D_global = torch.optim.Adam(D_global.parameters(), lr=learning_rate, betas=(0.5, 0.999))
    optimizer_D_local = torch.optim.Adam(D_local.parameters(), lr=learning_rate, betas=(0.5, 0.999))
    optimizer_G = torch.optim.Adam(G.parameters(), lr=learning_rate, betas=(0.5, 0.999))

    best_fid = float("inf")
    for epoch in range(num_epochs):
        fid = None
        ssim = None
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

            real_input_g = torch.cat([real_image, mask], dim=1)
            bboxes = get_bbox(mask)
            mask_patches = crop_patch(mask, bboxes)
            real_patches = crop_patch(real_image, bboxes)
            real_input_l = torch.cat([real_patches, mask_patches], dim=1)

            for _ in range(discriminator_updates):
                fake_image = fake_generate(G, masked_image, mask, detach=True)
                fake_input_g = torch.cat([fake_image, mask], dim=1)
                fake_patches = crop_patch(fake_image, bboxes)
                fake_input_l = torch.cat([fake_patches, mask_patches], dim=1)

                valid_real_g = D_global(real_input_g)
                d_loss_real_g = -torch.mean(valid_real_g)
                valid_fake_g = D_global(fake_input_g.detach())
                d_loss_fake_g = torch.mean(valid_fake_g)
                gp_g = loss.gradient_penalty(D_global, real_input_g, fake_input_g.detach())
                d_loss_g = d_loss_real_g + d_loss_fake_g + gp_lambda * gp_g

                optimizer_D_global.zero_grad()
                d_loss_g.backward()
                optimizer_D_global.step()

                valid_real_l = D_local(real_input_l)
                d_loss_real_l = -torch.mean(valid_real_l)
                valid_fake_l = D_local(fake_input_l.detach())
                d_loss_fake_l = torch.mean(valid_fake_l)
                gp_l = loss.gradient_penalty(D_local, real_input_l, fake_input_l.detach())
                d_loss_l = d_loss_real_l + d_loss_fake_l + gp_lambda * gp_l

                optimizer_D_local.zero_grad()
                d_loss_l.backward()
                optimizer_D_local.step()

                d_global_loss_epoch += d_loss_g.item()
                d_local_loss_epoch += d_loss_l.item()
                d_step += 1

            for _ in range(generator_updates):
                fake_image = fake_generate(G, masked_image, mask, detach=False)
                fake_input_g = torch.cat([fake_image, mask], dim=1)
                fake_patches = crop_patch(fake_image, bboxes)
                fake_input_l = torch.cat([fake_patches, mask_patches], dim=1)

                validity_fake_g, fake_features_g = D_global(fake_input_g, return_features=True)
                with torch.no_grad():
                    _, real_features_g = D_global(real_input_g, return_features=True)
                g_loss_adv_g = -torch.mean(validity_fake_g)
                fm_loss_g = loss.criterion_feature_matching(real_features_g, fake_features_g)

                validity_fake_l, fake_features_l = D_local(fake_input_l, return_features=True)
                with torch.no_grad():
                    _, real_features_l = D_local(real_input_l, return_features=True)
                g_loss_adv_l = -torch.mean(validity_fake_l)
                fm_loss_l = loss.criterion_feature_matching(real_features_l, fake_features_l)

                l1_loss_g = loss.l1_loss(fake_image, real_image, mask)
                l1_loss_l = loss.l1_loss(fake_patches, real_patches, mask_patches)
                g_loss = (
                    (g_loss_adv_g + g_loss_adv_l)
                    + (l1_loss_g + l1_loss_l) * l1_lambda
                    + (fm_loss_g + fm_loss_l) * fm_lambda
                )
                g_loss_epoch += g_loss.item()
                g_step += 1

                optimizer_G.zero_grad()
                g_loss.backward()
                optimizer_G.step()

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
            f"Epoch [{epoch + 1}/{num_epochs}], d_loss_g: {d_global_loss_epoch:.4f}, "
            f"d_loss_l: {d_local_loss_epoch:.4f}, g_loss: {g_loss_epoch:.4f}"
        )

        if epoch % eval_interval == 0:
            G.eval()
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
            fid, ssim = fid_ssim_evaluate(G, device, test_loader)
            log_eval(logger, epoch, fid, ssim)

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
                image_dir = os.path.join(save_dir, f"epoch_{epoch}")
                generate_and_save_images(G, device, test_loader, save_dir=image_dir)
                logger.info("Model saved at epoch %s with FID: %.4f", epoch, fid)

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
