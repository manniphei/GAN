import csv
import logging
import os

import torch


def setup_training_run(base_dir, experiment_name, mask_name, hyperparams, csv_fields):
    save_dir = os.path.join(base_dir, "model_save", mask_name)
    log_dir = os.path.join(base_dir, "logs")
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    csv_path = os.path.join(log_dir, f"{mask_name}.csv")
    log_path = os.path.join(log_dir, f"{mask_name}.log")
    logger_name = f"{experiment_name}.{mask_name}"
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not any(isinstance(handler, logging.FileHandler) and handler.baseFilename == os.path.abspath(log_path)
               for handler in logger.handlers):
        file_handler = logging.FileHandler(log_path)
        file_handler.setFormatter(logging.Formatter("%(asctime)s - %(message)s"))
        logger.addHandler(file_handler)

    logger.info("Training started: experiment=%s, mask=%s", experiment_name, mask_name)
    logger.info(
        "Hyperparameters: %s",
        ", ".join(f"{key}={value}" for key, value in hyperparams.items())
    )
    append_csv_header(csv_path, csv_fields)
    return logger, csv_path, save_dir


def append_csv_header(csv_path, fields):
    if os.path.isfile(csv_path) and os.path.getsize(csv_path) > 0:
        return
    with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(fields)


def append_csv_row(csv_path, fields, row):
    append_csv_header(csv_path, fields)
    with open(csv_path, "a", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields, extrasaction="ignore")
        writer.writerow({field: _csv_value(row.get(field)) for field in fields})


def log_epoch(logger, epoch, num_epochs, metrics):
    metric_text = " | ".join(f"{key}: {_format_metric(value)}" for key, value in metrics.items())
    logger.info("Epoch [%s/%s] | %s", epoch + 1, num_epochs, metric_text)


def log_eval(logger, epoch, fid, ssim):
    logger.info("[Eval] Epoch %s | FID=%s | SSIM=%s", epoch + 1, _format_metric(fid), _format_metric(ssim))


def save_checkpoint(path, G, discriminators, optimizers, epoch):
    checkpoint = {
        "G": G.state_dict(),
        "epoch": epoch,
    }
    checkpoint.update(_state_dicts(discriminators))
    checkpoint.update(_state_dicts(optimizers))
    torch.save(checkpoint, path)


def _state_dicts(items):
    if isinstance(items, dict):
        return {name: item.state_dict() for name, item in items.items()}
    return {"D": items.state_dict()}


def _format_metric(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _csv_value(value):
    if value is None:
        return ""
    return value
