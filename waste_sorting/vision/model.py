"""轻量级 FCOS 风格无锚框目标检测网络（纯 PyTorch，无 torchvision 依赖）。

结构：
    Conv stem (stride 4) → 3 个残差阶段 (stride 8/16/32) → 自顶向下 FPN
    → 共享检测头 (分类 logits / 边界框回归 / 中心度)

每个特征层每个位置预测：
    * 类别 logits（sigmoid + focal loss，支持多标签式独立判定）
    * 到目标框四边的距离 (l, t, r, b)，按 stride 做 exp 解码
    * 中心度 centerness，用于抑制离目标中心较远的低质量预测
无需预训练权重，在合成数据上从零训练即可收敛。
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    num_classes: int = 5
    width: int = 24
    fpn_channels: int = 48
    strides: tuple[int, ...] = (8, 16, 32)
    # 每层负责的目标尺寸范围（输入图像像素，按 max(l,t,r,b) 判定）
    size_ranges: tuple[tuple[float, float], ...] = ((0.0, 40.0), (40.0, 100.0), (100.0, 1e6))

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["strides"] = list(self.strides)
        d["size_ranges"] = [list(r) for r in self.size_ranges]
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModelConfig":
        return cls(
            num_classes=int(d.get("num_classes", 5)),
            width=int(d.get("width", 24)),
            fpn_channels=int(d.get("fpn_channels", 48)),
            strides=tuple(int(s) for s in d.get("strides", (8, 16, 32))),
            size_ranges=tuple(tuple(float(v) for v in r) for r in d.get("size_ranges", ((0, 40), (40, 100), (100, 1e6)))),
        )


class ConvBNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, stride: int = 1, act: bool = True) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, k, stride, k // 2, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = ConvBNAct(channels, channels, 3, 1)
        self.conv2 = ConvBNAct(channels, channels, 3, 1, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x + self.conv2(self.conv1(x)))


class FCOSLite(nn.Module):
    def __init__(self, config: ModelConfig | None = None) -> None:
        super().__init__()
        self.config = config or ModelConfig()
        c = self.config.width
        fpn = self.config.fpn_channels
        if len(self.config.strides) != len(self.config.size_ranges):
            raise ValueError("strides 与 size_ranges 长度必须一致")
        if len(self.config.strides) != 3:
            raise ValueError("当前实现固定使用 3 个特征层 (stride 8/16/32)")

        self.stem = nn.Sequential(ConvBNAct(3, c, 3, 2), ConvBNAct(c, c, 3, 2))  # /4
        self.stage1 = ResidualBlock(c)                                             # /4
        self.stage2 = nn.Sequential(ConvBNAct(c, 2 * c, 3, 2), ResidualBlock(2 * c))      # /8
        self.stage3 = nn.Sequential(ConvBNAct(2 * c, 3 * c, 3, 2), ResidualBlock(3 * c))  # /16
        self.stage4 = nn.Sequential(ConvBNAct(3 * c, 4 * c, 3, 2), ResidualBlock(4 * c))  # /32

        self.lateral2 = nn.Conv2d(2 * c, fpn, 1)
        self.lateral3 = nn.Conv2d(3 * c, fpn, 1)
        self.lateral4 = nn.Conv2d(4 * c, fpn, 1)
        self.smooth2 = ConvBNAct(fpn, fpn, 3, 1)
        self.smooth3 = ConvBNAct(fpn, fpn, 3, 1)
        self.smooth4 = ConvBNAct(fpn, fpn, 3, 1)

        self.head_conv1 = ConvBNAct(fpn, fpn, 3, 1)
        self.head_conv2 = ConvBNAct(fpn, fpn, 3, 1)
        self.cls_head = nn.Conv2d(fpn, self.config.num_classes, 1)
        self.reg_head = nn.Conv2d(fpn, 4, 1)
        self.ctr_head = nn.Conv2d(fpn, 1, 1)

        # 初始化：分类偏置取小先验，避免训练初期背景淹没正样本
        nn.init.constant_(self.cls_head.bias, -4.0)
        nn.init.zeros_(self.reg_head.bias)
        nn.init.zeros_(self.ctr_head.bias)

    def forward(self, x: torch.Tensor) -> dict[str, Any]:
        x = self.stage1(self.stem(x))
        c2 = self.stage2(x)
        c3 = self.stage3(c2)
        c4 = self.stage4(c3)

        p4 = self.lateral4(c4)
        p3 = self.lateral3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="nearest")
        p2 = self.lateral2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="nearest")
        feats = [self.smooth2(p2), self.smooth3(p3), self.smooth4(p4)]

        cls_logits, reg_raw, ctr_raw = [], [], []
        for feat in feats:
            h = self.head_conv2(self.head_conv1(feat))
            cls_logits.append(self.cls_head(h))
            reg_raw.append(self.reg_head(h))
            ctr_raw.append(self.ctr_head(h))
        return {
            "cls": cls_logits,       # list[Tensor(B, C, H, W)]
            "reg": reg_raw,          # list[Tensor(B, 4, H, W)]  顺序 l, t, r, b
            "ctr": ctr_raw,          # list[Tensor(B, 1, H, W)]
            "strides": list(self.config.strides),
            "size_ranges": list(self.config.size_ranges),
        }
