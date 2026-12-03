"""按配置训练、记录验证曲线和检查点；此入口从不读取测试集。"""

from data import ROOT, load_prepared_data
from models import build_model
from engine import (
    capture_rng, plot_history, restore_rng, run_epoch, save_checkpoint,
    seed_everything, seed_worker, write_json, write_metrics,
)

import argparse
import json
import math
import platform
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, Subset


def validate_config(config):
    expected = {"experiment", "model", "attention", "augmentation", "mixup_alpha",
                "dropout", "epochs", "batch_size", "workers", "learning_rate",
                "momentum", "weight_decay", "warmup_epochs", "seed", "amp"}
    if set(config) != expected:
        raise ValueError(f"Config keys differ: {set(config) ^ expected}")
    if config["model"] not in {"smallcnn", "resnet18"}:
        raise ValueError("Unknown model")
    if config["attention"] and config["model"] != "resnet18":
        raise ValueError("SE requires ResNet18")
    for field in ("epochs", "batch_size", "workers", "warmup_epochs", "seed"):
        if type(config[field]) is not int:
            raise ValueError(f"{field} must be an integer")
    for field in ("attention", "augmentation", "amp"):
        if type(config[field]) is not bool:
            raise ValueError(f"{field} must be boolean")
    if config["epochs"] < 1 or config["batch_size"] < 1 or config["workers"] < 0:
        raise ValueError("Invalid epochs, batch size or worker count")
    if not 0 <= config["warmup_epochs"] < config["epochs"]:
        raise ValueError("Warmup must be shorter than the training schedule")
    if (config["learning_rate"] <= 0 or config["weight_decay"] < 0
            or config["mixup_alpha"] < 0 or not 0 <= config["dropout"] < 1
            or not 0 <= config["momentum"] < 1):
        raise ValueError("Invalid optimizer, dropout or MixUp setting")


def make_loaders(train, validation, config):
    train_generator = torch.Generator().manual_seed(config["seed"])
    validation_generator = torch.Generator().manual_seed(config["seed"] + 1)
    common = {"batch_size": config["batch_size"], "num_workers": config["workers"],
              "pin_memory": True, "worker_init_fn": seed_worker,
              "persistent_workers": config["workers"] > 0}
    train_loader = DataLoader(train, shuffle=True, generator=train_generator, **common)
    validation_loader = DataLoader(validation, shuffle=False,
                                   generator=validation_generator, **common)
    targets = np.asarray(train.dataset.targets)[np.asarray(train.indices)]
    # 固定每类 200 张训练图片，在评估模式下计算干净训练指标，便于与验证比较。
    clean_indices = [train.indices[int(index)] for label in range(10)
                     for index in np.flatnonzero(targets == label)[:200]]
    clean_loader = DataLoader(Subset(validation.dataset, clean_indices),
                              batch_size=config["batch_size"], num_workers=0,
                              shuffle=False, pin_memory=True)
    return train_loader, validation_loader, clean_loader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, required=True, help="实验配置文件")
    parser.add_argument("--run-id", help="独立运行名称；已有结果默认拒绝覆盖")
    parser.add_argument("--seed", type=int, help="覆盖训练种子，不改变固定数据划分")
    parser.add_argument("--workers", type=int, help="覆盖数据加载进程数")
    parser.add_argument("--stop-after", type=int, help="短程试跑的总轮数，不压缩完整学习率计划")
    parser.add_argument("--resume", action="store_true", help="从本次运行的 last.pt 继续")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    for field in ("seed", "workers"):
        if getattr(args, field) is not None:
            config[field] = getattr(args, field)
    validate_config(config)
    target_epoch = args.stop_after if args.stop_after is not None else config["epochs"]
    if not 1 <= target_epoch <= config["epochs"]:
        parser.error("--stop-after must be between 1 and the configured epochs")
    run_id = args.run_id or f"{config['experiment']}_s{config['seed']}"
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        parser.error("--run-id may contain only letters, digits, underscores and hyphens")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; activate my_env")
    output = ROOT / "results" / "runs" / run_id
    weights = ROOT / "checkpoints" / run_id
    if output.exists() and not args.resume:
        raise FileExistsError(f"Run already exists: {run_id}; use another name or --resume")
    if args.resume and not (weights / "last.pt").exists():
        raise FileNotFoundError("Cannot resume without last.pt")
    output.mkdir(parents=True, exist_ok=True)
    weights.mkdir(parents=True, exist_ok=True)
    seed_everything(config["seed"])
    train, validation, metadata = load_prepared_data(augment=config["augmentation"])
    train_loader, validation_loader, clean_loader = make_loaders(train, validation, config)
    model = build_model(config["model"], config["dropout"], config["attention"]).cuda()
    optimizer = torch.optim.SGD(model.parameters(), lr=config["learning_rate"],
                                momentum=config["momentum"], weight_decay=config["weight_decay"])

    def lr_factor(epoch):
        warmup = config["warmup_epochs"]
        if epoch < warmup:
            return (epoch + 1) / warmup
        progress = (epoch - warmup) / (config["epochs"] - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.amp.GradScaler("cuda", enabled=config["amp"])
    history = []
    best_accuracy, best_loss, best_epoch = -1.0, float("inf"), 0
    if args.resume:
        # 仅加载本项目生成的可信检查点，不能据此加载来源不明的权重文件。
        checkpoint = torch.load(weights / "last.pt", map_location="cpu", weights_only=False)
        if checkpoint["config"] != config or checkpoint["split_sha256"] != metadata["split_sha256"]:
            raise ValueError("Resume config or data split differs from the checkpoint")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        history = checkpoint["history"]
        best_accuracy, best_loss, best_epoch = checkpoint["best"]
        restore_rng(checkpoint["rng"])
        train_loader.generator.set_state(checkpoint["train_generator"])
        validation_loader.generator.set_state(checkpoint["validation_generator"])
        if len(history) >= target_epoch:
            raise ValueError("Requested epochs are already complete; choose a larger stop point")
    environment = {
        "python": sys.version, "torch": torch.__version__, "torchvision": torchvision.__version__,
        "numpy": np.__version__, "platform": platform.platform(), "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0), "parameters": sum(p.numel() for p in model.parameters()),
        "split_sha256": metadata["split_sha256"], "test_used": False,
        "clean_train_count": 2000, "validation_count": len(validation),
        "cudnn_deterministic": True, "strict_deterministic_algorithms": False,
        "resume_limit": "Persistent worker RNG states are not restored; resumed augmentation need not be bitwise identical",
    }
    write_json(output / "config.json", config)
    write_json(output / "environment.json", environment)
    print(f"Run: {run_id}, model={config['model']}, target={target_epoch}/{config['epochs']}", flush=True)
    for epoch in range(len(history) + 1, target_epoch + 1):
        torch.cuda.synchronize()
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        learning_rate = optimizer.param_groups[0]["lr"]
        trained = run_epoch(model, train_loader, amp=config["amp"], optimizer=optimizer,
                            scaler=scaler, mixup_alpha=config["mixup_alpha"])
        clean = run_epoch(model, clean_loader, amp=config["amp"])
        validated = run_epoch(model, validation_loader, amp=config["amp"])
        torch.cuda.synchronize()
        row = {
            "epoch": epoch, "learning_rate": learning_rate,
            "train_objective_loss": trained["loss"], "augmented_train_accuracy": trained["accuracy"],
            "clean_train_loss": clean["loss"], "clean_train_accuracy": clean["accuracy"],
            "validation_loss": validated["loss"], "validation_accuracy": validated["accuracy"],
            "epoch_seconds": time.perf_counter() - started,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024 ** 2,
        }
        history.append(row)
        scheduler.step()
        # 仅验证集参与选权重；准确率相同时选择验证损失更低的轮次。
        if (validated["accuracy"] > best_accuracy or
                (validated["accuracy"] == best_accuracy and validated["loss"] < best_loss)):
            best_accuracy, best_loss, best_epoch = validated["accuracy"], validated["loss"], epoch
            save_checkpoint(weights / "best.pt", {
                "model": model.state_dict(), "config": config, "epoch": epoch,
                "split_sha256": metadata["split_sha256"],
                "validation_accuracy": best_accuracy, "validation_loss": best_loss,
            })
        save_checkpoint(weights / "last.pt", {
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "config": config, "split_sha256": metadata["split_sha256"], "history": history,
            "best": (best_accuracy, best_loss, best_epoch), "rng": capture_rng(),
            "train_generator": train_loader.generator.get_state(),
            "validation_generator": validation_loader.generator.get_state(),
        })
        write_metrics(output / "metrics.csv", history)
        plot_history(history, output / "learning_curves.png", run_id)
        steady_times = [item["epoch_seconds"] for item in history[1:]]
        summary = {
            "run_id": run_id, "completed_epochs": epoch, "scheduled_epochs": config["epochs"],
            "complete": epoch == config["epochs"], "test_used": False,
            "best_epoch": best_epoch, "best_validation_accuracy": best_accuracy,
            "best_validation_loss": best_loss,
            "epoch_loop_seconds": sum(item["epoch_seconds"] for item in history),
            "steady_epoch_seconds_median": float(np.median(steady_times)) if steady_times else None,
            "peak_allocated_mib": max(item["peak_allocated_mib"] for item in history),
            "timing_scope": "Train + clean train subset + validation; includes worker startup; excludes checkpoint/plot/file writes",
        }
        write_json(output / "summary.json", summary)
        print(f"epoch={epoch:3d} lr={learning_rate:.5f} "
              f"train_clean={clean['accuracy']:.2%} val={validated['accuracy']:.2%} "
              f"val_loss={validated['loss']:.4f} time={row['epoch_seconds']:.1f}s", flush=True)
    print(f"Saved: {output}; best validation={best_accuracy:.2%}, epoch={best_epoch}", flush=True)


if __name__ == "__main__":
    main()
