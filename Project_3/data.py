"""检查 CIFAR-10 固定划分，并分别构造训练和评估变换。"""

# 先加载 Pillow，避免本机环境中的动态链接库加载顺序冲突。
from PIL import Image  # noqa: F401

import hashlib
import json
from pathlib import Path

import numpy as np
from torch.utils.data import Subset
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SPLIT_PATH = DATA_DIR / "split_seed42.npz"
METADATA_PATH = DATA_DIR / "metadata.json"
SPLIT_SEED = 42


def stratified_split(targets, seed=SPLIT_SEED, validation_per_class=500):
    """仅划分官方训练集，固定每个类别的训练和验证数量。"""
    targets = np.asarray(targets)
    rng = np.random.default_rng(seed)
    train, validation = [], []
    for label in range(10):
        indices = np.flatnonzero(targets == label)
        if len(indices) != 5000:
            raise ValueError(f"Unexpected official training count for class {label}")
        rng.shuffle(indices)
        validation.extend(indices[:validation_per_class])
        train.extend(indices[validation_per_class:])
    train = np.asarray(train, dtype=np.int64)
    validation = np.asarray(validation, dtype=np.int64)
    rng.shuffle(train)
    rng.shuffle(validation)
    validate_split(targets, train, validation)
    return train, validation


def validate_split(targets, train, validation):
    targets = np.asarray(targets)
    if train.shape != (45000,) or validation.shape != (5000,):
        raise ValueError("Expected 45,000 training and 5,000 validation indices")
    joined = np.concatenate((train, validation))
    if not np.array_equal(np.sort(joined), np.arange(50000)):
        raise ValueError("Split must cover each official training image exactly once")
    for indices, expected in ((train, 4500), (validation, 500)):
        if not np.all(np.bincount(targets[indices], minlength=10) == expected):
            raise ValueError("Split is not class-balanced")


def split_digest(train, validation):
    digest = hashlib.sha256()
    for indices in (train, validation):
        digest.update(np.asarray(indices, dtype="<i8").tobytes())
    return digest.hexdigest()


def channel_statistics(images, indices):
    """仅用未增强的训练图片计算像素总体均值和标准差。"""
    total = np.zeros(3, dtype=np.float64)
    squares = np.zeros(3, dtype=np.float64)
    count = 0
    for offset in range(0, len(indices), 512):
        batch = images[indices[offset:offset + 512]].astype(np.float64) / 255.0
        total += batch.sum(axis=(0, 1, 2))
        squares += np.square(batch).sum(axis=(0, 1, 2))
        count += batch.shape[0] * batch.shape[1] * batch.shape[2]
    mean = total / count
    std = np.sqrt(np.maximum(squares / count - mean ** 2, 0))
    return mean.tolist(), std.tolist()


def make_transform(mean, std, augment=False):
    operations = []
    if augment:
        operations.extend([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(p=0.5),
        ])
    operations.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])
    return transforms.Compose(operations)


def load_prepared_data(augment=True):
    """分别建立数据集对象，防止验证集意外继承随机增强。"""
    if not METADATA_PATH.exists() or not SPLIT_PATH.exists():
        raise FileNotFoundError("Run python prepare_data.py first")
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    with np.load(SPLIT_PATH, allow_pickle=False) as split:
        train_indices = split["train_indices"]
        validation_indices = split["validation_indices"]
    if split_digest(train_indices, validation_indices) != metadata["split_sha256"]:
        raise ValueError("Saved split and metadata do not match")
    train_base = datasets.CIFAR10(
        root=DATA_DIR, train=True, download=False,
        transform=make_transform(metadata["mean"], metadata["std"], augment),
    )
    validation_base = datasets.CIFAR10(
        root=DATA_DIR, train=True, download=False,
        transform=make_transform(metadata["mean"], metadata["std"], False),
    )
    validate_split(train_base.targets, train_indices, validation_indices)
    return (
        Subset(train_base, train_indices.tolist()),
        Subset(validation_base, validation_indices.tolist()),
        metadata,
    )

