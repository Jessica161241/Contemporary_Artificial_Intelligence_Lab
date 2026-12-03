# 实验三：CIFAR-10 图像分类

实现自建 SmallCNN，以及适配 32×32 输入的 ResNet-18 上的 SE×MixUp 四组消融。五组均完成 30 轮，使用同一训练／验证划分，代码说明性注释为中文。

## 1. 已完成结果

| 模型 | 最佳轮次 | 验证准确率 | 测试准确率 | 测试 Macro-F1 | 测试交叉熵 |
|---|---:|---:|---:|---:|---:|
| SmallCNN | 30 | 92.04% | 91.23% | 91.23% | 0.2761 |
| ResNet-18 | 30 | 93.80% | 93.27% | 93.28% | 0.2315 |
| ResNet-18+MixUp | 29 | 93.90% | 93.66% | 93.65% | 0.2568 |
| ResNet-18+SE | 29 | 93.86% | 93.09% | 93.09% | 0.2279 |
| ResNet-18+SE+MixUp | 30 | 94.14% | 93.64% | 93.65% | 0.2208 |

完整消融按验证准确率选定 SE+MixUp 第 30 轮权重为主模型；原三组对照协议保留 MixUp 第 29 轮权重。测试集使用官方 10,000 张图片。实际配置、日志、预测概率与分析图均已保存。

MixUp 相对普通 ResNet 净增加 39 张正确预测：纠正 274 张错误，同时新增 235 张错误。其交叉熵较高，详细分析见报告和 `results/evaluation/test/error_analysis.json`。

## 2. 环境与依赖

实测：Windows 11、Python 3.13.12、PyTorch 2.7.1+cu118、torchvision 0.22.1+cu118、NumPy 2.4.6、Matplotlib 3.10.9、Pillow 12.1.1，GPU 为 RTX 4050 Laptop（6GB）。

本机使用已有环境：

```bat
conda activate my_env
```

如需另建复现环境，可使用以下命令；现有环境匹配时无需重新安装：

```bat
conda create -n cifar10_lab python=3.13 pip -y --override-channels -c https://repo.anaconda.com/pkgs/main
conda activate cifar10_lab
```

以下命令均在仓库的 `Project_3` 目录执行：

```bat
python -m pip install -r requirements.txt
```

训练和模型评估需要可用的 NVIDIA CUDA GPU。仅读取已保存预测进行离线分析时不使用 GPU。

本机 Pillow 与 PyTorch 存在加载顺序问题，代码入口会先导入 `PIL.Image`。PowerShell 若未使用正确环境，可用以下形式执行脚本：

```powershell
conda run --no-capture-output -n my_env python -u evaluate.py --split test
```

## 3. 数据准备

```bat
python prepare_data.py
```

程序从官方地址下载约 170 MB 的 CIFAR-10，校验文件后保存：

- 官方训练集内分层划分 45,000 张训练、5,000 张验证，划分种子 42。
- 每类训练 4,500 张、验证 500 张；索引位于 `data/split_seed42.npz`。
- RGB 均值和总体标准差仅由训练部分计算，位于 `data/metadata.json`。
- 测试集保持官方 10,000 张，不用于选参。
- 基础增强为补边 4 像素后的随机裁剪、水平翻转；验证和测试变换固定。

已有数据可用 `python prepare_data.py --no-download` 核验。原始数据和权重不纳入 Git。

## 4. 训练与从头复现

实验日志对应五组 `q30_` 配置。共同设置为 SGD、momentum=0.9、weight decay=0.0005、batch size=128、目标学习率 0.1、预热 3 轮后余弦衰减、混合精度、训练种子 42。SmallCNN 使用 Dropout=0.3，ResNet 不额外使用 Dropout；MixUp 的 α=0.2，SE 压缩比例为 16。

为保留仓库中的原始结果，从头复现时使用独立运行名称：

```bat
python -u train.py --config configs/q30_a1_smallcnn_aug.json --run-id repro_smallcnn_s42
python -u train.py --config configs/q30_b0_resnet18.json --run-id repro_resnet_s42
python -u train.py --config configs/q30_b2_resnet18_mixup.json --run-id repro_mixup_s42
python -u train.py --config configs/q30_b1_resnet18_se.json --run-id repro_se_s42
python -u train.py --config configs/q30_b3_resnet18_se_mixup.json --run-id repro_se_mixup_s42
```

每条完成后运行下一条。输出分别保存在 `results/runs/<运行名称>/` 和 `checkpoints/<运行名称>/`，不会覆盖原实验。五组训练与逐轮验证循环实测累计约 88 分钟；设备负载变化会影响实际耗时。

如中断，在对应命令末尾加 `--resume`。程序恢复模型、优化器、学习率和主进程随机状态；数据子进程的增强随机状态不恢复。若更换训练种子，使用 `--seed` 并更换运行名称。

训练曲线中的训练指标来自固定的 2,000 张无增强训练图片；验证指标来自全部 5,000 张验证图片。MixUp 的混合训练目标另存于 CSV，曲线使用普通交叉熵。

## 5. 选模与测试评估

### 复核原提交结果

如已具备原三组 `best.pt` 权重及数据：

```bat
python -u evaluate.py --split test
python analyze_results.py
```

权重路径为：

```text
checkpoints/q30_a1_smallcnn_aug_s42/best.pt
checkpoints/q30_b0_resnet18_s42/best.pt
checkpoints/q30_b2_resnet18_mixup_s42/best.pt
```

权重不在 Git 中；单独交付权重时应保留以上目录结构。`evaluation_protocol.json` 记录验证集选出的轮次及权重 SHA-256，评估前会核验。

### 评估从头复现的结果

先根据新运行的验证结果生成独立协议，再评估测试集：

```bat
python prepare_evaluation.py --run-ids repro_smallcnn_s42 repro_resnet_s42 repro_mixup_s42 --tag repro
python -u evaluate.py --split test --protocol evaluation_protocol_repro.json --output-tag repro
```

完成五组复现后，四组 ResNet 消融使用以下独立协议：

```bat
python prepare_evaluation.py --run-ids repro_resnet_s42 repro_se_s42 repro_mixup_s42 repro_se_mixup_s42 --tag repro_se
python -u evaluate.py --split test --protocol evaluation_protocol_repro_se.json --output-tag repro_se
python analyze_results.py --evaluation-dir results/evaluation/test_repro_se --run-ids repro_resnet_s42 repro_se_s42 repro_mixup_s42 repro_se_mixup_s42
```

复现评估保存在 `results/evaluation/test_repro/`，原提交结果仍在 `results/evaluation/test/`。选模只看验证准确率，准确率相同时取交叉熵更低的轮次。

每组评估输出：

| 文件 | 内容 |
|---|---|
| `metrics.json` | 总准确率、Macro-F1、交叉熵及评估设置 |
| `per_class.csv` | 每类准确率（recall）、precision、F1 |
| `predictions.csv / .npz` | 逐样本预测和十类概率 |
| `confusion_counts.csv` | 原始混淆计数 |
| `confusion_matrix.png` | 按真实类别归一化的混淆矩阵 |
| `errors.png` | 高置信度错误与固定种子随机错误 |
| `gradcam.png` | 验证集选定主模型的类别热图 |

Grad-CAM 使用最后特征阶段的 4×4 响应，展示两张错误和两张正确图片，分别针对真实与预测类别计算。

不需要权重和原始图片时，也可直接运行 `python analyze_results.py`，从仓库保存的概率重建原实验的配对错误和交叉熵分解。

## 6. 文件索引

```text
data.py                       固定划分、归一化与数据变换
models.py                     SmallCNN、ResNet-18 及可选 SE
engine.py                     共用训练、评估、绘图与检查点操作
train.py                      配置驱动的训练入口
prepare_data.py               数据下载、校验、统计与示例图
prepare_evaluation.py         验证集选模和权重指纹
evaluate.py                   测试指标、混淆矩阵和 Grad-CAM
analyze_results.py            已保存预测的离线分析
configs/q30_*.json            五组 30 轮配置
results/runs/q30_*/           实际配置、逐轮日志和训练曲线
results/tables/               数据及验证结果表
results/evaluation/test/      最终测试结果与分析图
```

## 7. SE×MixUp 消融与工程检查

### 30 轮 SE×MixUp 消融扩展

两组 SE 实验已完成，与普通 ResNet 和 MixUp 组共同构成两因素对照。除注意力和 MixUp 开关外，其余训练设置一致。

| 模型 | SE | MixUp | 最佳轮次 | 验证准确率 | 验证交叉熵 |
|---|---|---|---:|---:|---:|
| ResNet18 | 否 | 否 | 30 | 93.80% | 0.2167 |
| ResNet18+SE | 是 | 否 | 29 | 93.86% | 0.2153 |
| ResNet18+MixUp | 否 | 是 | 29 | 93.90% | 0.2486 |
| ResNet18+SE+MixUp | 是 | 是 | 30 | 94.14% | 0.2108 |

SE 增加 89,080 个参数，约为基线的 0.80%。无 MixUp 时，SE 的验证准确率增益为 0.06 个百分点；有 MixUp 时为 0.24 个百分点，二者差为 0.18 个百分点。这是当前单种子的观察。

组合组断电后从第 28 轮检查点继续，已完成第 29、30 轮。训练状态恢复，但数据加载工作进程的随机增强序列可能与连续运行不同。

扩展评估使用独立协议，由验证结果选择 SE+MixUp 第 30 轮权重；原三组协议和测试记录保留。生成协议和评估命令如下：

```bat
python prepare_evaluation.py --run-ids q30_b0_resnet18_s42 q30_b1_resnet18_se_s42 q30_b2_resnet18_mixup_s42 q30_b3_resnet18_se_mixup_s42 --tag se_ablation
python -u evaluate.py --split test --protocol evaluation_protocol_se_ablation.json --output-tag se_ablation
python analyze_results.py --evaluation-dir results/evaluation/test_se_ablation --run-ids q30_b0_resnet18_s42 q30_b1_resnet18_se_s42 q30_b2_resnet18_mixup_s42 q30_b3_resnet18_se_mixup_s42
```

验证汇总见 `results/tables/q30_validation_summary_se_ablation.csv`，曲线见 `results/figures/q30_validation_comparison_se_ablation.png`；扩展测试输出在 `results/evaluation/test_se_ablation/`。

四组测试评估已完成：

| 模型 | 测试准确率 | Macro-F1 | 测试交叉熵 |
|---|---:|---:|---:|
| ResNet18 | 93.27% | 93.28% | 0.2315 |
| ResNet18+SE | 93.09% | 93.09% | 0.2279 |
| ResNet18+MixUp | 93.66% | 93.65% | 0.2568 |
| ResNet18+SE+MixUp | 93.64% | 93.65% | 0.2208 |

组合组比单独 MixUp 少正确 2 张图片，交叉熵则降低 0.0360。SE 在没有 MixUp 时使测试准确率下降 0.18 个百分点，在有 MixUp 时下降 0.02 个百分点。验证集中的准确率增益未在测试集延续；组合组仍是扩展协议按验证结果选定的主模型。

逐样本比较显示，组合组纠正 218 张 MixUp 错误，同时新增 220 张错误。正确样本损失贡献由 0.1235 降至 0.0796，错误样本损失贡献由 0.1333 升至 0.1412，合计降低 0.0360。完整分解与各组配对计数见扩展目录的 `error_analysis.json`，可用上方离线命令重建。

### 功能检查与历史记录

```bat
python smoke_test.py
python check_training.py
python evaluate.py --self-check
```

三条命令分别检查小样本拟合及数据加载、MixUp/SE 混合精度更新、分类指标和 Grad-CAM。这些是实现检查，不作为分类效果对照。

早期试跑与中断运行的记录仍保留在 `results/runs/pilot_*` 和 `a0_smallcnn_plain_s42`；`summarize_pilots.py` 可重建早期耗时估计。六组 100 轮配置作为可选扩展保留。

## 参考实现

[Torchvision ResNet](https://github.com/pytorch/vision/blob/v0.22.1/torchvision/models/resnet.py)、[MixUp](https://arxiv.org/abs/1710.09412)、[Grad-CAM](https://arxiv.org/abs/1610.02391)、[可选 SE](https://arxiv.org/abs/1709.01507)。
