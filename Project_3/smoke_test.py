"""检查数据加载，并拟合 40 张训练图片；此结果不是泛化性能。"""

from data import ROOT, load_prepared_data
from models import SmallCNN

import argparse
import json
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=250)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use the verified my_env environment")
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(4)
    train, validation, metadata = load_prepared_data(augment=False)
    # 从训练部分每类选四张，不使用验证集或测试集进行拟合。
    targets = np.asarray(train.dataset.targets)[np.asarray(train.indices)]
    selected = np.concatenate([np.flatnonzero(targets == label)[:4] for label in range(10)])
    samples = [train[int(index)] for index in selected]
    images = torch.stack([sample[0] for sample in samples]).cuda()
    labels = torch.tensor([sample[1] for sample in samples], device="cuda")
    if images.shape != (40, 3, 32, 32) or not torch.isfinite(images).all():
        raise AssertionError("Invalid image batch")
    first, second = validation[0][0], validation[0][0]
    if not torch.equal(first, second):
        raise AssertionError("Validation transform is random")
    # 同时检查 Windows 多进程加载，提前发现子进程启动或序列化问题。
    loader = DataLoader(validation, batch_size=16, num_workers=2, shuffle=False)
    validation_images, validation_labels = next(iter(loader))
    if validation_images.shape != (16, 3, 32, 32) or validation_labels.shape != (16,):
        raise AssertionError("Invalid worker-loaded batch")
    model = SmallCNN(dropout=0.0).cuda()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    torch.cuda.reset_peak_memory_stats()
    history = []
    torch.cuda.synchronize()
    start = time.perf_counter()
    for step in range(args.steps + 1):
        if step % 25 == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                logits = model(images)
                loss = criterion(logits, labels).item()
                accuracy = (logits.argmax(1) == labels).float().mean().item()
            history.append({"step": step, "clean_eval_loss": loss, "accuracy": accuracy})
            print(f"step={step:3d} loss={loss:.6f} accuracy={accuracy:.1%}", flush=True)
        if step == args.steps:
            break
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(images), labels)
        if not torch.isfinite(loss):
            raise AssertionError("Non-finite training loss")
        loss.backward()
        optimizer.step()
    torch.cuda.synchronize()
    result = {
        "purpose": "Pipeline sanity check only; not validation/test performance",
        "seed": 42, "split_sha256": metadata["split_sha256"],
        "images": 40, "images_per_class": 4, "augmentation": False, "dropout": 0.0,
        "official_training_indices": [int(train.indices[int(index)]) for index in selected],
        "optimizer": "Adam", "learning_rate": 0.001, "steps": args.steps,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "device": torch.cuda.get_device_name(0),
        "elapsed_seconds": time.perf_counter() - start,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024 ** 2,
        "validation_transform_deterministic": True, "dataloader_workers_checked": 2,
        "history": history,
        "passed": history[-1]["accuracy"] >= 0.95 and history[-1]["clean_eval_loss"] < history[0]["clean_eval_loss"],
    }
    destination = ROOT / "results" / "raw" / "smoke_test.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{'PASS' if result['passed'] else 'FAIL'}: {destination}", flush=True)
    if not result["passed"]:
        raise AssertionError("Small-batch overfitting check failed; inspect the training pipeline")


if __name__ == "__main__":
    main()

