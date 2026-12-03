"""下载并校验 CIFAR-10，保存可复现的数据划分、统计量和示例图。"""

from data import (
    DATA_DIR, METADATA_PATH, ROOT, SPLIT_PATH, SPLIT_SEED,
    channel_statistics, make_transform, split_digest, stratified_split,
)

import argparse
import csv
import json
import platform
import socket
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from PIL import Image
from torchvision.datasets import CIFAR10


def save_figures(dataset, train_indices, metadata):
    directory = ROOT / "results" / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    targets = np.asarray(dataset.targets)
    fig, axes = plt.subplots(2, 5, figsize=(10, 4.5), layout="constrained")
    for label, axis in enumerate(axes.flat):
        index = train_indices[np.flatnonzero(targets[train_indices] == label)[0]]
        axis.imshow(dataset.data[index])
        axis.set_title(dataset.classes[label])
        axis.axis("off")
    fig.suptitle("CIFAR-10: one training example per class")
    fig.savefig(directory / "dataset_examples.png", dpi=160)
    plt.close(fig)

    torch.manual_seed(SPLIT_SEED)
    augment = make_transform(metadata["mean"], metadata["std"], augment=True)
    fig, axes = plt.subplots(2, 6, figsize=(11, 4), layout="constrained")
    mean = np.asarray(metadata["mean"])
    std = np.asarray(metadata["std"])
    for column, index in enumerate(train_indices[:6]):
        original = dataset.data[index]
        transformed = augment(Image.fromarray(original)).permute(1, 2, 0).numpy()
        axes[0, column].imshow(original)
        axes[1, column].imshow(np.clip(transformed * std + mean, 0, 1))
        axes[0, column].set_title(dataset.classes[dataset.targets[index]])
        for row in range(2):
            axes[row, column].axis("off")
    fig.suptitle("Original (top) / random crop and horizontal flip (bottom)")
    fig.savefig(directory / "augmentation_examples.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-download", action="store_true", help="Only verify existing data")
    args = parser.parse_args()
    socket.setdefaulttimeout(60)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading/verifying official CIFAR-10 (download if needed, about 170 MB)...", flush=True)
    dataset = CIFAR10(root=DATA_DIR, train=True, download=not args.no_download)
    # 构造函数会校验官方批次文件；这里只检查测试数据完整性，不评估模型。
    official_test = CIFAR10(root=DATA_DIR, train=False, download=False)
    if dataset.data.shape != (50000, 32, 32, 3) or len(official_test) != 10000:
        raise ValueError("Unexpected dataset size")
    print("Computing the fixed split and training-only normalization statistics...", flush=True)
    train_indices, validation_indices = stratified_split(dataset.targets)
    repeated = stratified_split(dataset.targets)
    if not all(np.array_equal(a, b) for a, b in zip((train_indices, validation_indices), repeated)):
        raise AssertionError("Split is not reproducible")
    mean, std = channel_statistics(dataset.data, train_indices)
    metadata = {
        "dataset": "CIFAR-10", "source_url": CIFAR10.url,
        "archive_md5": CIFAR10.tgz_md5, "split_seed": SPLIT_SEED,
        "split_sha256": split_digest(train_indices, validation_indices),
        "train_count": 45000, "validation_count": 5000, "test_count": 10000,
        "train_per_class": 4500, "validation_per_class": 500,
        "classes": dataset.classes, "mean": mean, "std": std,
        "statistics_scope": "45,000 training images only, without augmentation",
        "test_usage": "Integrity/size checks only; no evaluation or model selection",
    }
    # 已有实验划分不一致时立即停止，避免静默覆盖历史实验条件。
    if SPLIT_PATH.exists():
        with np.load(SPLIT_PATH, allow_pickle=False) as previous:
            if not (np.array_equal(previous["train_indices"], train_indices)
                    and np.array_equal(previous["validation_indices"], validation_indices)):
                raise ValueError("Existing split differs; inspect it before replacing")
    else:
        np.savez_compressed(SPLIT_PATH, train_indices=train_indices,
                            validation_indices=validation_indices)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    tables = ROOT / "results" / "tables"
    raw = ROOT / "results" / "raw"
    tables.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    with (tables / "class_counts.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["class_id", "class_name", "train", "validation", "test"])
        for label, name in enumerate(dataset.classes):
            writer.writerow([label, name, 4500, 500, official_test.targets.count(label)])
    environment = {
        "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "numpy": np.__version__, "matplotlib": matplotlib.__version__,
        "cuda_runtime": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "pillow_imported_before_torch": True,
    }
    (raw / "environment.json").write_text(json.dumps(environment, indent=2) + "\n", encoding="utf-8")
    save_figures(dataset, train_indices, metadata)
    print(json.dumps(metadata, indent=2), flush=True)
    print("PASS: checksums, shapes, balanced/disjoint/exhaustive split, reproducibility", flush=True)


if __name__ == "__main__":
    main()

