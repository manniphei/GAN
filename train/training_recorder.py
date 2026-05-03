import csv
import logging
import os

import torch


def setup_training_run(base_dir, experiment_name, mask_name, hyperparams, csv_fields):
    """
    初始化一次训练任务：
    - 创建模型保存目录和日志目录
    - 创建 logger（写入 .log 文件）
    - 初始化 CSV 文件（记录训练指标）

    返回：
        logger: 日志记录器
        csv_path: CSV文件路径
        save_dir: 模型保存目录
    """
    # 模型保存路径：base_dir/model_save/某种mask方式
    save_dir = os.path.join(base_dir, "model_save", mask_name)

    # 日志目录
    log_dir = os.path.join(base_dir, "logs")

    # 如果目录不存在就创建
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    # CSV文件路径（记录每个epoch指标）
    csv_path = os.path.join(log_dir, f"{mask_name}.csv")

    # 日志文件路径
    log_path = os.path.join(log_dir, f"{mask_name}.log")

    # logger名字（防止不同实验冲突）
    logger_name = f"{experiment_name}.{mask_name}"
    logger = logging.getLogger(logger_name)

    # 设置日志级别
    logger.setLevel(logging.INFO)

    # 不向父logger传播（避免重复打印）
    logger.propagate = False

    # 避免重复添加 handler（否则日志会重复写入）
    if not any(isinstance(handler, logging.FileHandler) and handler.baseFilename == os.path.abspath(log_path)
               for handler in logger.handlers):
        file_handler = logging.FileHandler(log_path)
        file_handler.setFormatter(logging.Formatter("%(asctime)s - %(message)s"))
        logger.addHandler(file_handler)

    # 记录训练开始信息
    logger.info("Training started: experiment=%s, mask=%s", experiment_name, mask_name)

    # 记录超参数
    logger.info(
        "Hyperparameters: %s",
        ", ".join(f"{key}={value}" for key, value in hyperparams.items())
    )

    # 初始化CSV表头
    append_csv_header(csv_path, csv_fields)

    return logger, csv_path, save_dir


def append_csv_header(csv_path, fields):
    """
    如果CSV文件不存在或为空，则写入表头
    """
    # 如果文件存在且非空，就不用写表头
    if os.path.isfile(csv_path) and os.path.getsize(csv_path) > 0:
        return

    # 写入表头
    with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(fields)


def append_csv_row(csv_path, fields, row):
    """
    向CSV中追加一行数据

    参数：
        fields: 列名（顺序固定）
        row: dict类型，一行数据
    """
    # 确保表头存在
    append_csv_header(csv_path, fields)

    with open(csv_path, "a", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fields, extrasaction="ignore")

        # 按fields顺序写入，同时处理None值
        writer.writerow({field: csv_value(row.get(field)) for field in fields})


def log_epoch(logger, epoch, num_epochs, metrics):
    """
    记录每个epoch的训练指标

    metrics: dict，比如 {"D_loss":..., "G_loss":...}
    """
    # 拼接指标字符串
    metric_text = " | ".join(f"{key}: {format_metric(value)}" for key, value in metrics.items())

    # 写入日志
    logger.info("Epoch [%s/%s] | %s", epoch + 1, num_epochs, metric_text)


def log_eval(logger, epoch, fid, ssim):
    """
    记录评估指标（如FID、SSIM）
    """
    logger.info("[Eval] Epoch %s | FID=%s | SSIM=%s", epoch + 1, format_metric(fid), format_metric(ssim))


def save_checkpoint(path, G, discriminators, optimizers, epoch):
    """
    保存模型 checkpoint

    包含：
    - 生成器参数
    - 判别器参数（可以是多个）
    - 优化器参数
    - 当前epoch
    """
    checkpoint = {
        "G": G.state_dict(),
        "epoch": epoch,
    }

    # 加入判别器参数
    checkpoint.update(state_dicts(discriminators))

    # 加入优化器参数
    checkpoint.update(state_dicts(optimizers))

    # 保存到文件
    torch.save(checkpoint, path)


def state_dicts(items):
    """
    统一处理 state_dict：
    - 如果是dict（多个模型），分别保存
    - 如果是单个模型，默认键为"D"
    """
    if isinstance(items, dict):
        return {name: item.state_dict() for name, item in items.items()}

    return {"D": items.state_dict()}


def format_metric(value):
    """
    格式化指标
    """
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def csv_value(value):
    """
    CSV中None值处理：
    None → 空字符串（避免写成 'None'）
    """
    if value is None:
        return ""
    return value
