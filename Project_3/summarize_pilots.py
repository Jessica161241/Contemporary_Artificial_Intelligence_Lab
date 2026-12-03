"""从试跑日志重建前五轮汇总与曲线，并给出明确区分假设的预算估计。"""

from data import ROOT
from engine import plot_history, write_json

import csv
import json
import statistics


def main():
    rows = []
    for run_id, model in (("pilot_a1_s42", "SmallCNN"), ("pilot_b0_s42", "CIFAR-ResNet18")):
        directory = ROOT / "results" / "runs" / run_id
        environment = json.loads((directory / "environment.json").read_text(encoding="utf-8"))
        with (directory / "metrics.csv").open(encoding="utf-8", newline="") as stream:
            history = [{key: float(value) if value else None for key, value in row.items()}
                       for row in csv.DictReader(stream)]
        if len(history) < 5:
            raise ValueError(f"Pilot has fewer than five epochs: {run_id}")
        # 只比较相同的前五轮；续训检查产生的额外轮次不纳入此表。
        compared = history[:5]
        best = max(compared, key=lambda item: (item["validation_accuracy"], -item["validation_loss"]))
        median = statistics.median(item["epoch_seconds"] for item in compared[1:])
        rows.append({
            "run_id": run_id, "model": model, "parameters": environment["parameters"],
            "compared_epochs": 5, "best_epoch": int(best["epoch"]),
            "best_validation_accuracy": best["validation_accuracy"],
            "steady_epoch_seconds_median": median,
            "peak_allocated_mib": max(item["peak_allocated_mib"] for item in compared),
        })
        plot_history(compared, directory / "first5_curves.png", f"{model}: first 5 epochs (pilot)")
    with (ROOT / "results" / "tables" / "pilot_summary.csv").open(
            "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    cnn_seconds, residual_seconds = [row["steady_epoch_seconds_median"] for row in rows]
    # 注意力整轮耗时尚未测量：以下比例是预算假设，不能当作实验结果。
    baseline_hours = (2 * 100 * cnn_seconds + 4 * 100 * residual_seconds) / 3600
    conservative_hours = (2 * 100 * cnn_seconds + 2 * 100 * residual_seconds
                          + 2 * 100 * residual_seconds * 1.25) * 1.2 / 3600
    write_json(ROOT / "results" / "raw" / "budget_estimate.json", {
        "basis": "First five pilot epochs; median of epochs 2-5",
        "epochs_per_run": 100, "runs": 6, "baseline_only_hours": baseline_hours,
        "estimated_hours_with_assumptions": conservative_hours,
        "assumed_se_time_multiplier": 1.25, "assumed_io_and_contingency_multiplier": 1.2,
        "measured_se_full_epoch": False, "test_used": False,
    })
    print(json.dumps(rows, indent=2), flush=True)
    print(f"Estimated suite time with stated assumptions: {conservative_hours:.2f} hours", flush=True)


if __name__ == "__main__":
    main()
