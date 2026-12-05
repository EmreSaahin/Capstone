"""Model backbones with unified (logits, penultimate_features) extraction.

Supports:
- resnet50: CIFAR-10 adapted ResNet-50 (3x3 stride-1 stem, no maxpool, 32x32 input)
- wrn28_10: WideResNet-28-10 (Zagoruyko & Komodakis, 2016, 32x32 input)
- vit_small: timm vit_small_patch16_224 (ImageNet-1k pretrained, 224x224 input)
"""

from __future__ import annotations

from typing import Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50


class CIFARResNet50(nn.Module):
    """Standard CIFAR-adapted ResNet-50 (3x3 conv1, identity maxpool)."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        net = resnet50(weights=None)
        net.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        net.maxpool = nn.Identity()
        net.fc = nn.Linear(net.fc.in_features, num_classes)
        self.net = net
        self.feature_dim = 2048

    def forward_with_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        m = self.net
        x = m.conv1(x)
        x = m.bn1(x)
        x = m.relu(x)
        x = m.maxpool(x)

        x = m.layer1(x)
        x = m.layer2(x)
        x = m.layer3(x)
        x = m.layer4(x)

        x = m.avgpool(x)
        feats = torch.flatten(x, 1)
        logits = m.fc(feats)
        return logits, feats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_features(x)
        return logits


class _WRNBasicBlock(nn.Module):
    def __init__(self, in_planes: int, out_planes: int, stride: int, drop_rate: float = 0.0) -> None:
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_planes)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_planes, out_planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.drop_rate = drop_rate
        self.equal_in_out = in_planes == out_planes
        self.conv_shortcut = (
            None
            if self.equal_in_out
            else nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, padding=0, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.equal_in_out:
            x = self.relu1(self.bn1(x))
            out = self.conv1(x)
        else:
            out = self.conv1(self.relu1(self.bn1(x)))
        out = self.relu2(self.bn2(out))
        if self.drop_rate > 0:
            out = F.dropout(out, p=self.drop_rate, training=self.training)
        out = self.conv2(out)
        shortcut = x if self.equal_in_out else self.conv_shortcut(x)
        return out + shortcut


class _WRNBlockGroup(nn.Module):
    def __init__(self, nb_layers: int, in_planes: int, out_planes: int, stride: int, drop_rate: float = 0.0) -> None:
        super().__init__()
        layers = []
        for i in range(nb_layers):
            layers.append(
                _WRNBasicBlock(
                    in_planes if i == 0 else out_planes,
                    out_planes,
                    stride if i == 0 else 1,
                    drop_rate,
                )
            )
        self.layer = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)


class WideResNet28_10(nn.Module):
    """WideResNet-28-10 for 32x32 CIFAR images."""

    def __init__(self, num_classes: int = 10, depth: int = 28, widen_factor: int = 10, drop_rate: float = 0.0) -> None:
        super().__init__()
        assert (depth - 4) % 6 == 0
        n = (depth - 4) // 6
        channels = [16, 16 * widen_factor, 32 * widen_factor, 64 * widen_factor]

        self.conv1 = nn.Conv2d(3, channels[0], kernel_size=3, stride=1, padding=1, bias=False)
        self.block1 = _WRNBlockGroup(n, channels[0], channels[1], stride=1, drop_rate=drop_rate)
        self.block2 = _WRNBlockGroup(n, channels[1], channels[2], stride=2, drop_rate=drop_rate)
        self.block3 = _WRNBlockGroup(n, channels[2], channels[3], stride=2, drop_rate=drop_rate)
        self.bn1 = nn.BatchNorm2d(channels[3])
        self.relu = nn.ReLU(inplace=True)
        self.fc = nn.Linear(channels[3], num_classes)
        self.feature_dim = channels[3]

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.constant_(m.bias, 0)

    def forward_with_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.conv1(x)
        out = self.block1(out)
        out = self.block2(out)
        out = self.block3(out)
        out = self.relu(self.bn1(out))
        out = F.adaptive_avg_pool2d(out, 1)
        feats = torch.flatten(out, 1)
        logits = self.fc(feats)
        return logits, feats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_features(x)
        return logits


class TimmViTSmall(nn.Module):
    """timm ViT-Small/16 (224x224) wrapper exposing penultimate features."""

    def __init__(self, num_classes: int = 10, pretrained: bool = True, model_name: str = "vit_small_patch16_224") -> None:
        super().__init__()
        self.net = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)
        self.feature_dim = self.net.num_features

    def forward_with_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        tokens = self.net.forward_features(x)
        feats = self.net.forward_head(tokens, pre_logits=True)
        logits = self.net.head(feats)
        return logits, feats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_features(x)
        return logits


def build_model(model_name: str, num_classes: int = 10, pretrained: bool = True) -> nn.Module:
    name = model_name.lower()
    if name == "resnet50":
        return CIFARResNet50(num_classes=num_classes)
    if name == "wrn28_10":
        return WideResNet28_10(num_classes=num_classes)
    if name == "vit_small":
        return TimmViTSmall(num_classes=num_classes, pretrained=pretrained)
    raise ValueError(f"Unknown model name: {model_name}. Expected one of resnet50, wrn28_10, vit_small.")
