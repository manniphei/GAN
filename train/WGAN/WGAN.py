import os

import torch

import dataprocess as dp
import loss
from model.discriminator_base import Discriminator
from model.generator_base import Generator
from result_generate.FID_SSID import fid_ssim_evaluate
from result_generate.img_representation import generate_and_save_images
from train.training_recorder import append_csv_row, log_epoch, log_eval, save_checkpoint, setup_training_run
from utils import fake_generate, set_seed


random_speed = 456
set_seed(random_speed)
learning_rate = 0.0001
batch_size = 512
num_epochs = 80
num_workers = 6
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

scale = 0.1
gp_lambda = 10
l1_lambda = 30
discriminator_updates = 1
generator_updates = 2
eval_interval = 5
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def train(mask_fn):
    mask_name = mask_fn.__name__
    csv_fields = ["epoch", "D_loss", "G_loss", "FID", "SSIM"]
    logger, csv_path, save_dir = setup_training_run(
        BASE_DIR,
        "WGAN",
        mask_name,
        {
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "num_epochs": num_epochs,
            "num_workers": num_workers,
            "scale": scale,
            "gp_lambda": gp_lambda,
            "l1_lambda": l1_lambda,
            "generator_updates": generator_updates,
            "discriminator_updates": discriminator_updates,
            "eval_interval": eval_interval,
        },
        csv_fields,
    )
    train_loader, valid_loader, test_loader = dp.dataprocess(batch_size, num_workers, mask_fn, scale)

    D = Discriminator()
    G = Generator()
    D.to(device)
    G.to(device)
    optimizer_D = torch.optim.Adam(D.parameters(), lr=learning_rate, betas=(0.5, 0.999))
    optimizer_G = torch.optim.Adam(G.parameters(), lr=learning_rate, betas=(0.5, 0.999))

    best_fid = float("inf")
    for epoch in range(num_epochs):
        fid = None
        ssim = None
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

            for _ in range(discriminator_updates):
                fake_image = fake_generate(G, masked_image, mask, detach=True)
                fake_input = torch.cat([fake_image, mask], dim=1)
                outputs = D(real_input)
                d_loss_real = -torch.mean(outputs)
                outputs = D(fake_input.detach())
                d_loss_fake = torch.mean(outputs)
                gp = loss.gradient_penalty(D, real_input, fake_input.detach())
                d_loss = d_loss_real + d_loss_fake + gp_lambda * gp
                d_loss_epoch += d_loss.item()
                d_step += 1

                optimizer_D.zero_grad()
                d_loss.backward()
                optimizer_D.step()

            for _ in range(generator_updates):
                fake_image = fake_generate(G, masked_image, mask, detach=False)
                fake_input = torch.cat([fake_image, mask], dim=1)
                outputs = D(fake_input)
                l1_loss = loss.l1_loss(fake_image, real_image, mask)
                g_loss = -torch.mean(outputs) + l1_loss * l1_lambda
                g_loss_epoch += g_loss.item()
                g_step += 1

                optimizer_G.zero_grad()
                g_loss.backward()
                optimizer_G.step()

        d_loss_epoch /= d_step
        g_loss_epoch /= g_step
        log_epoch(logger, epoch, num_epochs, {"D": d_loss_epoch, "G": g_loss_epoch})
        print(f"Epoch [{epoch + 1}/{num_epochs}], d_loss: {d_loss_epoch:.4f}, g_loss: {g_loss_epoch:.4f}")

        if epoch % eval_interval == 0:
            G.eval()
            save_checkpoint(
                os.path.join(save_dir, f"model_epoch_{epoch}.pth"),
                G,
                {"D": D},
                {"optimizer_G": optimizer_G, "optimizer_D": optimizer_D},
                epoch,
            )
            fid, ssim = fid_ssim_evaluate(G, device, test_loader)
            log_eval(logger, epoch, fid, ssim)

            if fid < best_fid:
                best_fid = fid
                save_checkpoint(
                    os.path.join(save_dir, "best_model.pth"),
                    G,
                    {"D": D},
                    {"optimizer_G": optimizer_G, "optimizer_D": optimizer_D},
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
                "D_loss": d_loss_epoch,
                "G_loss": g_loss_epoch,
                "FID": fid,
                "SSIM": ssim,
            },
        )
