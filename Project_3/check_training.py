"""检查混合标签损失、注意力更新和混合精度训练，不读取真实图片。"""

from data import ROOT
from models import build_model
from engine import run_epoch, seed_everything, write_json

import math
import torch
from torch.nn import functional as functional
from torch.utils.data import DataLoader, TensorDataset


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("Activate the verified GPU environment first")
    seed_everything(42)
    # 独立地用软标签交叉熵核对两个硬标签损失的加权表达式。
    logits = torch.randn(4, 10, device="cuda")
    labels = torch.tensor([0, 1, 2, 3], device="cuda")
    permutation = torch.tensor([1, 0, 3, 2], device="cuda")
    coefficient = 0.3
    soft_labels = (coefficient * functional.one_hot(labels, 10)
                   + (1 - coefficient) * functional.one_hot(labels[permutation], 10)).float()
    expected = -(soft_labels * logits.log_softmax(1)).sum(1).mean()
    actual = (coefficient * functional.cross_entropy(logits, labels)
              + (1 - coefficient) * functional.cross_entropy(logits, labels[permutation]))
    assert torch.allclose(actual, expected, atol=1e-6)

    # 用随机输入检查组合分支的前后向，不把随机输入的指标当作实验性能。
    model = build_model("resnet18", dropout=0.0, attention=True).cuda()
    loader = DataLoader(TensorDataset(torch.randn(8, 3, 32, 32), torch.arange(8)), batch_size=4)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    before = model.layer1[0].se.gate[1].weight.detach().clone()
    trained = run_epoch(model, loader, amp=True, optimizer=optimizer, scaler=scaler, mixup_alpha=0.2)
    evaluated = run_epoch(model, loader, amp=True)
    assert math.isfinite(trained["loss"]) and trained["accuracy"] is None
    assert math.isfinite(evaluated["loss"]) and 0 <= evaluated["accuracy"] <= 1
    assert not torch.equal(before, model.layer1[0].se.gate[1].weight)
    result = {
        "purpose": "Synthetic-input implementation checks, not model performance",
        "mixup_loss_matches_soft_targets": True, "se_weights_updated": True,
        "mixup_training_accuracy_suppressed": True, "amp_forward_backward": True,
        "test_data_used": False,
    }
    write_json(ROOT / "results" / "raw" / "training_checks.json", result)
    print("PASS: MixUp loss, SE update, AMP forward/backward, evaluation mode", flush=True)


if __name__ == "__main__":
    main()
