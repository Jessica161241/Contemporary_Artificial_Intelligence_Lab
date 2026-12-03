"""汇总已完成的实验，并在读取测试数据前冻结验证集选模结果。"""

from data import ROOT, METADATA_PATH
from engine import write_json

import csv
import argparse
import hashlib
import json
import re
from datetime import datetime, timedelta, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-ids", nargs="+",
                        default=["q30_a1_smallcnn_aug_s42", "q30_b0_resnet18_s42", "q30_b2_resnet18_mixup_s42"],
                        help="指定运行名称；图例根据各运行的配置生成")
    parser.add_argument("--tag", help="复现实验的文件后缀，保留原提交结果")
    args = parser.parse_args()
    if any(not re.fullmatch(r"[A-Za-z0-9_-]+", name) for name in args.run_ids):
        parser.error("Invalid run name")
    if args.tag and not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        parser.error("Invalid output tag")
    suffix = f"_{args.tag}" if args.tag else ""
    if len(set(args.run_ids)) != len(args.run_ids):
        parser.error("Run names must be unique")
    candidates = []
    seeds = set()
    for run_id in args.run_ids:
        config = json.loads((ROOT / "results" / "runs" / run_id / "config.json").read_text(encoding="utf-8"))
        label = "SmallCNN" if config["model"] == "smallcnn" else "ResNet18"
        if config["attention"]:
            label += " + SE"
        if config["mixup_alpha"]:
            label += " + MixUp"
        candidates.append((run_id, label))
        seeds.add(config["seed"])
    if len(seeds) != 1:
        raise ValueError("Use the same training seed within one comparison")
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    rows, frozen = [], []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for run_id, label in candidates:
        directory = ROOT / "results" / "runs" / run_id
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        environment = json.loads((directory / "environment.json").read_text(encoding="utf-8"))
        if not summary["complete"] or summary["completed_epochs"] != 30 or summary["test_used"]:
            raise ValueError(f"Incomplete or incompatible run: {run_id}")
        if environment["split_sha256"] != metadata["split_sha256"]:
            raise ValueError("Candidate runs used different data splits")
        with (directory / "metrics.csv").open(encoding="utf-8", newline="") as stream:
            history = [{key: float(value) if value else None for key, value in item.items()}
                       for item in csv.DictReader(stream)]
        best = history[summary["best_epoch"] - 1]
        if best["validation_accuracy"] != summary["best_validation_accuracy"]:
            raise ValueError("Best-epoch summary disagrees with CSV")
        row = {"run_id": run_id, "model": label, "best_epoch": summary["best_epoch"],
               "validation_accuracy": best["validation_accuracy"],
               "validation_cross_entropy": best["validation_loss"],
               "clean_train_accuracy": best["clean_train_accuracy"],
               "generalization_gap": best["clean_train_accuracy"] - best["validation_accuracy"],
               "epoch_loop_minutes": summary["epoch_loop_seconds"] / 60,
               "parameters": environment["parameters"]}
        rows.append(row)
        with (ROOT / "checkpoints" / run_id / "best.pt").open("rb") as stream:
            fingerprint = hashlib.file_digest(stream, "sha256").hexdigest()
        frozen.append({"run_id": run_id, "best_epoch": summary["best_epoch"],
                       "validation_accuracy": best["validation_accuracy"],
                       "validation_cross_entropy": best["validation_loss"],
                       "checkpoint_sha256": fingerprint})
        axes[0].plot([item["epoch"] for item in history],
                     [item["validation_loss"] for item in history], label=label)
        axes[1].plot([item["epoch"] for item in history],
                     [100 * item["validation_accuracy"] for item in history], label=label)
    selected = max(rows, key=lambda item: (item["validation_accuracy"], -item["validation_cross_entropy"]))
    path = ROOT / f"evaluation_protocol{suffix}.json"
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    frozen_date = existing["frozen_date"] if existing else datetime.now(timezone(timedelta(hours=8))).date().isoformat()
    protocol = {
        "frozen_date": frozen_date, "split_sha256": metadata["split_sha256"],
        "selection_rule": "Highest validation accuracy; lower validation cross-entropy breaks ties",
        "primary_run": selected["run_id"], "models": frozen,
        "test_policy": ("Evaluate all three declared comparisons; do not reselect or tune using test results"
                        if len(rows) == 3 else
                        "Evaluate all declared comparisons; do not reselect or tune using test results"),
        "training_seed": next(iter(seeds)), "inference_precision": "float32",
    }
    if existing is not None and existing != protocol:
        raise ValueError("Existing frozen protocol differs; refusing to replace it")
    write_json(path, protocol)
    with (ROOT / "results" / "tables" / f"q30_validation_summary{suffix}.csv").open(
            "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for axis in axes:
        axis.set_xlabel("Epoch")
        axis.legend()
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Validation cross-entropy")
    axes[1].set_ylabel("Validation accuracy (%)")
    fig.suptitle(f"{len(rows)} 30-epoch experiments, training seed {next(iter(seeds))}")
    fig.savefig(ROOT / "results" / "figures" / f"q30_validation_comparison{suffix}.png", dpi=160)
    plt.close(fig)
    print(json.dumps(rows, indent=2), flush=True)
    print(f"Frozen primary model: {selected['run_id']}; test data not read", flush=True)


if __name__ == "__main__":
    main()
