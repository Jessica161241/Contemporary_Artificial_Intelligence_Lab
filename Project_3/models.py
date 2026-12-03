"""自建 CNN、适配小图像的 ResNet-18，以及 SE 通道注意力。"""

# 先加载图像库，避免本机动态链接库冲突。
from PIL import Image  # noqa: F401
from torch import nn
from torchvision.models.resnet import BasicBlock, ResNet


class SmallCNN(nn.Module):
    def __init__(self, dropout=0.3):
        super().__init__()
        layers = []
        input_channels = 3
        for output_channels in (64, 128, 256):
            for _ in range(2):
                layers.extend([
                    nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False),
                    nn.BatchNorm2d(output_channels),
                    nn.ReLU(inplace=True),
                ])
                input_channels = output_channels
            layers.append(nn.MaxPool2d(2))
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(256, 10),
        )

    def forward(self, images):
        return self.classifier(self.features(images))


class SqueezeExcitation(nn.Module):
    """先压缩空间维度，再根据输入特征生成每个通道的缩放系数。"""

    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, features):
        return features * self.gate(features)


class SEBasicBlock(BasicBlock):
    """在残差分支的第二次归一化之后、残差相加之前加入 SE。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.se = SqueezeExcitation(self.bn2.num_features)

    def forward(self, features):
        identity = features
        output = self.relu(self.bn1(self.conv1(features)))
        output = self.se(self.bn2(self.conv2(output)))
        if self.downsample is not None:
            identity = self.downsample(features)
        return self.relu(output + identity)


def build_model(name, dropout=0.3, attention=False):
    """统一创建模型；所有模型随机初始化，不下载预训练权重。"""
    if name == "smallcnn":
        if attention:
            raise ValueError("SE attention is only configured for ResNet18")
        return SmallCNN(dropout=dropout)
    if name == "resnet18":
        model = ResNet(SEBasicBlock if attention else BasicBlock, [2, 2, 2, 2], num_classes=10)
        # 32×32 图片不使用原版入口的大卷积和最大池化，保留更多空间信息。
        model.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        model.maxpool = nn.Identity()
        nn.init.kaiming_normal_(model.conv1.weight, mode="fan_out", nonlinearity="relu")
        return model
    raise ValueError(f"Unknown model: {name}")

