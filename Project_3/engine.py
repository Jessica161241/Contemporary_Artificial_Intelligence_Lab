"""共用训练、评估、随机数管理和结果绘图，确保各组实验统计口径一致。"""

# 避免本机动态链接库加载顺序冲突。
from PIL import Image  # noqa: F401

import csv
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import torch
from torch import nn


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(4)


def seed_worker(_worker_id):
    """由 DataLoader 分配的种子同步初始化子进程中的其他随机数库。"""
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def capture_rng():
    return {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all(),
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def run_epoch(model, loader, *, amp, optimizer=None, scaler=None, mixup_alpha=0.0):
    """按图片数加权累计指标；MixUp 下不报告容易误解的训练准确率。"""
    training = optimizer is not None
    model.train(training)
    criterion = nn.CrossEntropyLoss()
    totals = torch.zeros(3, dtype=torch.float64, device="cuda")
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images = images.cuda(non_blocking=True)
            labels = labels.cuda(non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            mixing = training and mixup_alpha > 0
            if mixing:
                coefficient = float(np.random.beta(mixup_alpha, mixup_alpha))
                permutation = torch.randperm(len(images), device=images.device)
                images = coefficient * images + (1 - coefficient) * images[permutation]
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits = model(images)
                if mixing:
                    loss = (coefficient * criterion(logits, labels)
                            + (1 - coefficient) * criterion(logits, labels[permutation]))
                else:
                    loss = criterion(logits, labels)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss; inspect input and learning rate")
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            totals[0] += loss.detach().double() * len(images)
            if not mixing:
                totals[1] += (logits.detach().argmax(1) == labels).sum()
            totals[2] += len(images)
    loss_sum, correct, count = totals.tolist()
    if count == 0:
        raise ValueError("Empty data loader")
    return {"loss": loss_sum / count,
            "accuracy": None if training and mixup_alpha > 0 else correct / count}


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def save_checkpoint(path, checkpoint):
    """先写临时文件再替换，避免中断时破坏上一份完整权重。"""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def write_metrics(path, history):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    temporary.replace(path)


def plot_history(history, destination, title):
    """用无增强训练子集和验证集的同口径指标绘图，不混用增强目标函数。"""
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for prefix, label in (("clean_train", "Clean training subset (2,000)"),
                          ("validation", "Validation (5,000)")):
        axes[0].plot(epochs, [row[f"{prefix}_loss"] for row in history], label=label)
        axes[1].plot(epochs, [100 * row[f"{prefix}_accuracy"] for row in history], label=label)
    axes[0].set_ylabel("Cross-entropy")
    axes[1].set_ylabel("Accuracy (%)")
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(alpha=0.2)
        axis.legend()
    fig.suptitle(title)
    fig.savefig(destination, dpi=160)
    plt.close(fig)

