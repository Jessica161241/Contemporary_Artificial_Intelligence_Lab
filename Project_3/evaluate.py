"""按已冻结的验证集选模协议评估模型，输出指标、误分类及 Grad-CAM。"""

from data import DATA_DIR, METADATA_PATH, ROOT, load_prepared_data, make_transform
from models import build_model
from engine import seed_everything, write_json

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as functional
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10


def classification_metrics(labels, predictions, classes):
    matrix = np.bincount(labels * classes + predictions, minlength=classes ** 2).reshape(classes, classes)
    correct = np.diag(matrix).astype(float)
    support, predicted = matrix.sum(1), matrix.sum(0)
    recall = np.divide(correct, support, out=np.zeros(classes), where=support > 0)
    precision = np.divide(correct, predicted, out=np.zeros(classes), where=predicted > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(classes), where=(precision + recall) > 0)
    return matrix, precision, recall, f1


def save_csv(path, headers, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)


@torch.inference_mode()
def predict(model, loader):
    model.eval()
    probabilities, targets, loss_sum = [], [], 0.0
    for images, labels in loader:
        images, labels = images.cuda(), labels.cuda()
        logits = model(images)
        loss_sum += functional.cross_entropy(logits, labels, reduction="sum").item()
        probabilities.append(logits.softmax(1).cpu().numpy())
        targets.append(labels.cpu().numpy())
    return np.concatenate(targets), np.concatenate(probabilities), loss_sum / len(loader.dataset)


def draw_confusion(matrix, names, destination):
    support = matrix.sum(1, keepdims=True)
    normalized = np.divide(matrix, support, out=np.zeros_like(matrix, dtype=float), where=support > 0)
    fig, axis = plt.subplots(figsize=(9, 8), layout="constrained")
    plot = axis.imshow(normalized, vmin=0, vmax=1, cmap="Blues")
    axis.set_xticks(range(len(names)), names, rotation=45, ha="right")
    axis.set_yticks(range(len(names)), names)
    axis.set_xlabel("Predicted class")
    axis.set_ylabel("True class")
    axis.set_title("Row-normalized confusion matrix (%)")
    for row in range(len(names)):
        for column in range(len(names)):
            axis.text(column, row, f"{normalized[row, column] * 100:.1f}",
                      ha="center", va="center", fontsize=8,
                      color="white" if normalized[row, column] > 0.5 else "black")
    fig.colorbar(plot, ax=axis, shrink=0.8, label="Fraction of true class")
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def original_image(dataset, index, metadata):
    image, _ = dataset[int(index)]
    rgb = image.permute(1, 2, 0).numpy() * np.asarray(metadata["std"]) + np.asarray(metadata["mean"])
    return image, np.clip(rgb, 0, 1)


def draw_errors(dataset, labels, predictions, confidence, names, metadata, destination):
    errors = np.flatnonzero(labels != predictions)
    ranked = errors[np.argsort(-confidence[errors], kind="stable")]
    confident = ranked[:6]
    remaining = np.setdiff1d(errors, confident)
    random_cases = np.random.default_rng(42).choice(remaining, min(6, len(remaining)), replace=False)
    selected = np.concatenate((confident, random_cases))
    fig, axes = plt.subplots(3, 4, figsize=(11, 8), layout="constrained")
    for axis in axes.flat:
        axis.axis("off")
    for position, index in enumerate(selected):
        axis = axes.flat[position]
        axis.imshow(original_image(dataset, index, metadata)[1])
        axis.set_title(f"#{index}: {names[labels[index]]} -> {names[predictions[index]]}\n"
                       f"confidence={confidence[index]:.3f}", fontsize=9)
    fig.suptitle("Errors: up to 6 highest-confidence cases, then up to 6 seeded random cases")
    fig.savefig(destination, dpi=160)
    plt.close(fig)
    return selected.tolist()


def generate_cam(model, layer, image, target):
    """用目标分数对卷积特征的梯度生成粗粒度热图，不更新模型参数。"""
    captured = {}

    def capture(_module, _inputs, output):
        captured["activation"] = output
        output.register_hook(lambda gradient: captured.update(gradient=gradient))

    handle = layer.register_forward_hook(capture)
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = model(image.unsqueeze(0))
            logits[0, int(target)].backward()
            weights = captured["gradient"].mean((2, 3), keepdim=True)
            cam = (weights * captured["activation"]).sum(1, keepdim=True).relu()
            cam = functional.interpolate(cam, size=(32, 32), mode="bilinear", align_corners=False)
            cam = cam[0, 0].detach()
            cam = cam / cam.max().clamp_min(1e-12)
        return cam.cpu().numpy()
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)


def draw_cams(model, dataset, labels, predictions, confidence, names, metadata, destination):
    errors = np.flatnonzero(labels != predictions)
    wrong = errors[np.argsort(-confidence[errors], kind="stable")][:2]
    correct = np.flatnonzero(labels == predictions)
    controls = np.random.default_rng(42).choice(correct, min(2, len(correct)), replace=False)
    selected = np.concatenate((wrong, controls))
    if len(selected) == 0:
        return []
    fig, axes = plt.subplots(len(selected), 3, figsize=(9, 3 * len(selected)),
                              squeeze=False, layout="constrained")
    target_layer = model.layer4[-1] if hasattr(model, "layer4") else model.features[-1]
    for row, index in enumerate(selected):
        image, rgb = original_image(dataset, index, metadata)
        axes[row, 0].imshow(rgb)
        axes[row, 0].set_title(f"#{index}: true={names[labels[index]]}\n"
                              f"pred={names[predictions[index]]}, p={confidence[index]:.3f}")
        for column, target in ((1, predictions[index]), (2, labels[index])):
            cam = generate_cam(model, target_layer, image.cuda(), target)
            heat = plt.get_cmap("jet")(cam)[..., :3]
            axes[row, column].imshow(np.clip(0.65 * rgb + 0.35 * heat, 0, 1))
            axes[row, column].set_title(f"{'Predicted' if column == 1 else 'True'} target: {names[target]}")
        for axis in axes[row]:
            axis.axis("off")
    fig.suptitle("Grad-CAM: final feature stage; coarse 4x4 maps resized to 32x32")
    fig.savefig(destination, dpi=160)
    plt.close(fig)
    return selected.tolist()


def self_check():
    # 用可手算的矩阵核对分类指标，包括没有真实样本的类别。
    matrix, precision, recall, f1 = classification_metrics(np.array([0, 0, 1]), np.array([0, 1, 1]), 3)
    assert np.array_equal(matrix, [[1, 1, 0], [0, 1, 0], [0, 0, 0]])
    assert np.allclose(precision, [1, 0.5, 0]) and np.allclose(recall, [0.5, 1, 0])
    assert np.allclose(f1, [2 / 3, 2 / 3, 0])
    torch.set_num_threads(4)
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3, padding=1), torch.nn.ReLU(),
                                torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(4, 10))
    before = [parameter.detach().clone() for parameter in model.parameters()]
    cam = generate_cam(model, model[0], torch.randn(3, 32, 32), 0)
    assert cam.shape == (32, 32) and np.isfinite(cam).all()
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters()))
    print("PASS: confusion orientation, per-class metrics, Grad-CAM shape and unchanged weights")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["validation", "test"], help="显式选择评估数据部分")
    parser.add_argument("--self-check", action="store_true", help="只运行无真实数据的 CPU 自检")
    parser.add_argument("--protocol", type=Path, default=ROOT / "evaluation_protocol.json",
                        help="选模协议；复现实验可使用独立协议文件")
    parser.add_argument("--output-tag", help="输出目录后缀，避免覆盖原评估结果")
    args = parser.parse_args()
    if args.self_check:
        self_check()
        return
    if args.split is None:
        parser.error("Specify --split test or --split validation")
    if args.output_tag and not re.fullmatch(r"[A-Za-z0-9_-]+", args.output_tag):
        parser.error("Invalid output tag")
    if not torch.cuda.is_available():
        raise RuntimeError("Activate my_env before evaluation")
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    if metadata["split_sha256"] != protocol["split_sha256"]:
        raise ValueError("Data split differs from the frozen protocol")
    # 在读取测试图片之前，先核对所有权重指纹，避免评估时偷偷替换候选模型。
    for item in protocol["models"]:
        with (ROOT / "checkpoints" / item["run_id"] / "best.pt").open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != item["checkpoint_sha256"]:
                raise ValueError(f"Frozen checkpoint changed: {item['run_id']}")
    seed_everything(42)
    if args.split == "test":
        dataset = CIFAR10(DATA_DIR, train=False, download=False,
                          transform=make_transform(metadata["mean"], metadata["std"]))
    else:
        _, dataset, _ = load_prepared_data(augment=False)
    loader = DataLoader(dataset, batch_size=256, num_workers=0, shuffle=False)
    names = metadata["classes"]
    output_name = f"{args.split}_{args.output_tag}" if args.output_tag else args.split
    output = ROOT / "results" / "evaluation" / output_name
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "protocol.json", protocol)
    summaries = []
    for item in protocol["models"]:
        run_id = item["run_id"]
        print(f"Evaluating {run_id} on {args.split} ({len(dataset)} images)...", flush=True)
        checkpoint = torch.load(ROOT / "checkpoints" / run_id / "best.pt",
                                map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        if checkpoint["split_sha256"] != protocol["split_sha256"] or checkpoint["epoch"] != item["best_epoch"]:
            raise ValueError("Checkpoint metadata differs from the frozen protocol")
        model = build_model(config["model"], config["dropout"], config["attention"]).cuda()
        model.load_state_dict(checkpoint["model"])
        torch.cuda.synchronize()
        started = time.perf_counter()
        labels, probabilities, nll = predict(model, loader)
        elapsed = time.perf_counter() - started
        predictions, confidence = probabilities.argmax(1), probabilities.max(1)
        matrix, precision, recall, f1 = classification_metrics(labels, predictions, len(names))
        directory = output / run_id
        directory.mkdir(exist_ok=True)
        np.savez_compressed(directory / "predictions.npz", labels=labels, probabilities=probabilities)
        indices = dataset.indices if hasattr(dataset, "indices") else range(len(dataset))
        save_csv(directory / "predictions.csv", ["dataset_index", "true", "predicted", "confidence"],
                 zip(indices, labels, predictions, confidence))
        save_csv(directory / "per_class.csv", ["class", "support", "class_accuracy_recall", "precision", "f1"],
                 zip(names, matrix.sum(1), recall, precision, f1))
        save_csv(directory / "confusion_counts.csv", ["true/predicted", *names],
                 [[name, *row] for name, row in zip(names, matrix.tolist())])
        draw_confusion(matrix, names, directory / "confusion_matrix.png")
        cases = draw_errors(dataset, labels, predictions, confidence, names, metadata, directory / "errors.png")
        result = {"run_id": run_id, "split": args.split, "count": len(dataset),
                  "accuracy": float((labels == predictions).mean()), "macro_f1": float(f1.mean()),
                  "cross_entropy": nll, "checkpoint_epoch": checkpoint["epoch"],
                  "primary_model": run_id == protocol["primary_run"],
                  "precision": "float32", "batch_size": 256, "workers": 0,
                  "inference_loop_seconds": elapsed, "error_example_positions": cases,
                  "error_sampling": "Up to 6 highest-confidence errors, then up to 6 seeded random errors"}
        if result["primary_model"]:
            result["gradcam_positions"] = draw_cams(model, dataset, labels, predictions, confidence,
                                                    names, metadata, directory / "gradcam.png")
        write_json(directory / "metrics.json", result)
        summaries.append(result)
        print(f"{run_id}: {args.split} accuracy={result['accuracy']:.2%}, "
              f"macro-F1={result['macro_f1']:.2%}, CE={nll:.4f}", flush=True)
        del model
    write_json(output / "summary.json", summaries)
    save_csv(output / "summary.csv", ["run_id", "accuracy", "macro_f1", "cross_entropy", "primary_model"],
             [[row[key] for key in ["run_id", "accuracy", "macro_f1", "cross_entropy", "primary_model"]]
              for row in summaries])
    print(f"Saved: {output}; primary model remains {protocol['primary_run']} (selected on validation)", flush=True)


if __name__ == "__main__":
    main()
