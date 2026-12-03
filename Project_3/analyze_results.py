"""仅用已保存的测试预测分析错误变化与置信度，不重新推理或训练。"""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-dir", type=Path, default=ROOT / "results" / "evaluation" / "test",
                        help="包含各模型预测与指标的评估目录")
    parser.add_argument("--run-ids", nargs="+", help="要分析的运行名称，默认原三组")
    args = parser.parse_args()
    directory = args.evaluation_dir
    names = json.loads((ROOT / "data" / "metadata.json").read_text(encoding="utf-8"))["classes"]
    runs = args.run_ids or ["q30_a1_smallcnn_aug_s42", "q30_b0_resnet18_s42", "q30_b2_resnet18_mixup_s42"]
    records, correctness = {}, {}
    reference_labels = None
    for run_id in runs:
        with np.load(directory / run_id / "predictions.npz", allow_pickle=False) as saved:
            labels, probabilities = saved["labels"], saved["probabilities"].astype(np.float64)
        if reference_labels is None:
            reference_labels = labels
        if not np.array_equal(reference_labels, labels):
            raise ValueError("Prediction files do not refer to the same examples")
        if not np.allclose(probabilities.sum(1), 1, atol=1e-5):
            raise ValueError("Invalid probabilities")
        predictions = probabilities.argmax(1)
        correct = predictions == labels
        correctness[run_id] = correct
        true_probability = probabilities[np.arange(len(labels)), labels]
        if np.any(true_probability <= 0):
            raise ValueError("Zero true-label probabilities prevent finite loss decomposition")
        losses = -np.log(true_probability)
        matrix = np.bincount(labels * 10 + predictions, minlength=100).reshape(10, 10)
        off_diagonal = matrix.copy()
        np.fill_diagonal(off_diagonal, 0)
        pairs = np.argsort(-off_diagonal.ravel(), kind="stable")[:8]
        metrics = json.loads((directory / run_id / "metrics.json").read_text(encoding="utf-8"))
        if not np.isclose(correct.mean(), metrics["accuracy"]):
            raise ValueError("Saved metrics disagree with predictions")
        records[run_id] = {
            "correct": int(correct.sum()), "wrong": int((~correct).sum()),
            "mean_confidence_correct": float(probabilities.max(1)[correct].mean()),
            "mean_confidence_wrong": float(probabilities.max(1)[~correct].mean()),
            "correct_loss_contribution": float(losses[correct].sum() / len(labels)),
            "wrong_loss_contribution": float(losses[~correct].sum() / len(labels)),
            "cross_entropy_from_probabilities": float(losses.mean()),
            "top_confusions": [{"true": names[index // 10], "predicted": names[index % 10],
                                 "count": int(off_diagonal.ravel()[index])} for index in pairs],
        }
    def compare(first, second):
        baseline, improved = correctness[first], correctness[second]
        return {
            "first": first, "second": second,
            "both_correct": int((baseline & improved).sum()),
            "both_wrong": int((~baseline & ~improved).sum()),
            "corrected_by_second": int((~baseline & improved).sum()),
            "new_errors_with_second": int((baseline & ~improved).sum()),
            "net_correct_gain": int(improved.sum() - baseline.sum()),
        }
    result = {"models": records,
              "paired_comparisons": [compare(a, b) for a, b in itertools.combinations(runs, 2)],
              "scope": "Descriptive analysis of frozen test predictions; no model reselection or tuning"}
    if args.run_ids is None:
        baseline, improved = correctness[runs[1]], correctness[runs[2]]
        result["paired_resnet_vs_mixup"] = {
            "both_correct": int((baseline & improved).sum()),
            "both_wrong": int((~baseline & ~improved).sum()),
            "corrected_by_mixup": int((~baseline & improved).sum()),
            "new_errors_with_mixup": int((baseline & ~improved).sum()),
            "net_correct_gain": int(improved.sum() - baseline.sum()),
        }
    (directory / "error_analysis.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
