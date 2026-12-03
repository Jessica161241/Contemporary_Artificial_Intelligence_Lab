# Contemporary_Artificial_Intelligence_Lab

本仓库保存《当代人工智能》课程的实验代码、运行说明及实验结果。

## 仓库结构

```text
Contemporary_Artificial_Intelligence_Lab/
├── README.md
├── Project_1/                 # 实验一：文本分类
│   └── README.md
├── Project_2/                 # 实验二：搜索算法
│   └── README.md
└── Project_3/                 # 实验三：图像分类
    └── README.md
```

各实验的依赖、输入格式、配置和完整运行步骤见对应目录的 README。下面的命令均从仓库根目录开始执行。

## Project_1：文本分类

- **任务**：新闻组文本 10 分类
- **方法**：TF-IDF + 逻辑回归 / 线性 SVM
- **输出**：`predictions.csv`、`loss_lr.png`、`loss_svm.png`
- **详细说明**：[Project_1/README.md](Project_1/README.md)

```bash
cd Project_1
pip install -r requirements.txt
python main_experiment.py
```

## Project_2：搜索算法

- **任务**：迷宫寻路、加权地形寻路、博弈树求值、竞争环境下的宝藏分配
- **方法**：A*、Minimax、Alpha-beta 剪枝，并比较启发函数、搜索深度、访问顺序及缓存的影响
- **输出**：四题求解结果；`results/raw/` 原始记录、`results/tables/` 结果表、`results/figures/` 图表
- **详细说明**：[Project_2/README.md](Project_2/README.md)

运行四题示例和正确性检查，仅需 Python 标准库：

```bash
cd Project_2
python main.py
python test_correctness.py
```

在 `Project_2` 目录中运行完整对照实验和绘图：

```bash
pip install -r requirements.txt
python -m experiments.run_experiments
python -m experiments.plot_results
```

实验中的随机输入使用固定种子，具体设置见各实验说明。重复运行时，确定性结果应保持一致；耗时会随运行环境与系统负载变化。

## Project_3：图像分类

- **任务**：CIFAR-10 十分类，固定 45,000 张训练、5,000 张验证、10,000 张测试。
- **方法**：自建 SmallCNN，以及 ResNet-18 上的 SE×MixUp 四组消融；五组均完成 30 轮训练。
- **输出**：训练与验证曲线、整体及每类指标、混淆矩阵、误分类图片、Grad-CAM、逐样本预测及离线错误分析。
- **详细说明**：[Project_3/README.md](Project_3/README.md)，包含依赖安装、数据准备、从头训练和评估命令。

| 模型 | 验证准确率 | 测试准确率 | 测试 Macro-F1 |
|---|---:|---:|---:|
| SmallCNN | 92.04% | 91.23% | 91.23% |
| ResNet-18 | 93.80% | 93.27% | 93.28% |
| ResNet-18+MixUp | 93.90% | 93.66% | 93.65% |
| ResNet-18+SE | 93.86% | 93.09% | 93.09% |
| ResNet-18+SE+MixUp | 94.14% | 93.64% | 93.65% |

完整消融按验证集结果选择 SE+MixUp 第 30 轮权重为主模型，原三组对照保留 MixUp 第 29 轮权重。实际配置与日志见 `Project_3/results/runs/`，测试结果分别见 `Project_3/results/evaluation/test/` 与 `test_se_ablation/`。

本机已有 GPU 环境 `my_env`，在仓库根目录执行以下命令可复核测试结果（需要本地数据和三组最佳权重）：

```bash
conda activate my_env
cd Project_3
python -u evaluate.py --split test
python analyze_results.py
```

尚未配置环境、缺少权重或需要从头复现时，按项目 README 的对应步骤运行。数据和模型权重不纳入 Git；逐样本概率、图表和日志保存在仓库中。

SE 消融扩展评估已完成。扩展协议按验证结果选择 SE+MixUp 第 30 轮权重，测试准确率为 93.64%，交叉熵为 0.2208；单独 MixUp 的对应结果为 93.66%、0.2568。扩展协议为 `Project_3/evaluation_protocol_se_ablation.json`，四组指标和曲线见项目 README。

工程自检、早期试跑及可选扩展的记录保留在项目中。
