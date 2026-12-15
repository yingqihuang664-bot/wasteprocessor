"""物料细分类网络（第二阶段）：对检测框裁剪区域做 5 类材质分类。

为什么采用"定位 + 分类"两阶段：
* 一阶段检测器只需判断"哪里是物料"（单前景类），更容易学、定位精度高；
* 裁剪区域可保持原始分辨率送入小型 CNN，充分利用木纹、瓦楞纸压痕、石膏护面纸、
  砖孔/骨料颗粒等细粒度纹理，分类准确率显著高于在低分辨率特征图上直接分 5 类；
* 分类器仅约 0.13M 参数，CPU 训练数十秒到数分钟，推理可与检测批量流水执行。
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from torch.utils.data import DataLoader, Dataset

from ..config import CLASS_NAMES

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclass
class CropClassifierConfig:
    num_classes: int = 5
    crop_size: int = 64
    width: int = 24
    dropout: float = 0.15

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CropClassifierConfig":
        return cls(
            num_classes=int(d.get("num_classes", 5)),
            crop_size=int(d.get("crop_size", 64)),
            width=int(d.get("width", 24)),
            dropout=float(d.get("dropout", 0.15)),
        )


class ConvBNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class CropClassifier(nn.Module):
    """小型卷积分类器：6 层 3×3 卷积（stride 32 总下采样）+ 全局平均池化 + 全连接。"""

    def __init__(self, config: CropClassifierConfig | None = None) -> None:
        super().__init__()
        self.config = config or CropClassifierConfig()
        w = self.config.width
        self.features = nn.Sequential(
            ConvBNAct(3, w, 2),          # 32
            ConvBNAct(w, 2 * w, 2),      # 16
            ConvBNAct(2 * w, 2 * w, 1),
            ConvBNAct(2 * w, 3 * w, 2),  # 8
            ConvBNAct(3 * w, 3 * w, 1),
            ConvBNAct(3 * w, 4 * w, 2),  # 4
        )
        self.dropout = nn.Dropout(self.config.dropout)
        self.fc = nn.Linear(4 * w, self.config.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.adaptive_avg_pool2d(self.features(x), 1).flatten(1)
        return self.fc(self.dropout(h))


# ---------------------------------------------------------------------------
# 裁剪与预处理（训练与推理共用，保证分布一致）
# ---------------------------------------------------------------------------

def crop_box_with_margin(box: list[float] | tuple[float, ...], width: int, height: int, margin: float = 0.06) -> tuple[int, int, int, int]:
    """按检测框外扩 margin 比例并裁剪到图像范围，返回整数 (x1, y1, x2, y2)。"""
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    mx, my = bw * margin, bh * margin
    cx1 = int(max(0, round(x1 - mx)))
    cy1 = int(max(0, round(y1 - my)))
    cx2 = int(min(width, round(x2 + mx)))
    cy2 = int(min(height, round(y2 + my)))
    if cx2 - cx1 < 2 or cy2 - cy1 < 2:
        cx1, cy1 = int(max(0, min(x1, width - 2))), int(max(0, min(y1, height - 2)))
        cx2, cy2 = min(width, cx1 + 2), min(height, cy1 + 2)
    return cx1, cy1, cx2, cy2


def crop_to_tensor(image: Image.Image, box: list[float] | tuple[float, ...], crop_size: int, margin: float = 0.06) -> torch.Tensor:
    w, h = image.size
    c = image.crop(crop_box_with_margin(box, w, h, margin)).resize((crop_size, crop_size), Image.BILINEAR)
    arr = np.asarray(c, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


class CropDataset(Dataset):
    """基于标注框的裁剪分类数据集（train 启用增强，val 关闭）。"""

    def __init__(self, data_dir: str | Path, split: str, crop_size: int = 64, augment: bool = False, seed: int = 0) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.crop_size = int(crop_size)
        self.augment = augment
        ann_path = self.data_dir / "annotations" / f"{split}.json"
        if not ann_path.exists():
            raise FileNotFoundError(f"找不到标注文件：{ann_path}")
        with ann_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        self.images = {int(img["id"]): img for img in data["images"]}
        self.categories = {int(c["id"]): c["name"] for c in data.get("categories", [])}
        self.samples: list[tuple[int, int, list[float]]] = []
        for ann in data["annotations"]:
            img_id = int(ann["image_id"])
            if img_id not in self.images:
                continue
            x, y, bw, bh = ann["bbox"]
            if bw < 2 or bh < 2:
                continue
            self.samples.append((img_id, int(ann["category_id"]), [float(x), float(y), float(x + bw), float(y + bh)]))
        self._rng = random.Random(seed)
        self._cache: dict[int, Image.Image] = {}

    def __len__(self) -> int:
        return len(self.samples)

    def _image(self, img_id: int) -> Image.Image:
        if img_id not in self._cache:
            self._cache[img_id] = Image.open(self.data_dir / self.images[img_id]["file_name"]).convert("RGB")
        return self._cache[img_id]

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        img_id, label, box = self.samples[index]
        image = self._image(img_id)
        w, h = image.size
        x1, y1, x2, y2 = box
        margin = 0.06
        if self.augment:
            # 模拟检测框抖动：随机外扩、平移与缩放，使分类器适应不完美定位
            bw, bh = x2 - x1, y2 - y1
            margin = self._rng.uniform(0.0, 0.16)
            dx, dy = self._rng.uniform(-0.05, 0.05) * bw, self._rng.uniform(-0.05, 0.05) * bh
            scale = self._rng.uniform(0.92, 1.08)
            cx, cy = (x1 + x2) / 2 + dx, (y1 + y2) / 2 + dy
            bw, bh = bw * scale, bh * scale
            box = [cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2]
        cx1, cy1, cx2, cy2 = crop_box_with_margin(box, w, h, margin)
        crop = image.crop((cx1, cy1, cx2, cy2)).resize((self.crop_size, self.crop_size), Image.BILINEAR)
        if self.augment:
            if self._rng.random() < 0.5:
                crop = crop.transpose(Image.FLIP_LEFT_RIGHT)
            if self._rng.random() < 0.7:
                crop = ImageEnhance.Brightness(crop).enhance(self._rng.uniform(0.8, 1.2))
                crop = ImageEnhance.Contrast(crop).enhance(self._rng.uniform(0.8, 1.2))
                crop = ImageEnhance.Color(crop).enhance(self._rng.uniform(0.8, 1.2))
        arr = np.asarray(crop, dtype=np.float32) / 255.0
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))), int(label)


# ---------------------------------------------------------------------------
# 推理接口
# ---------------------------------------------------------------------------

@torch.no_grad()
def classify_boxes(
    image: Image.Image,
    boxes: list[list[float]] | torch.Tensor,
    classifier: CropClassifier,
    crop_size: int | None = None,
    batch_size: int = 64,
    margin: float = 0.06,
) -> list[dict[str, Any]]:
    """对同一张图上的若干检测框分类，返回每个框的 {label, prob, probs}。"""
    if isinstance(boxes, torch.Tensor):
        boxes_list = boxes.tolist()
    else:
        boxes_list = [list(map(float, b)) for b in boxes]
    if not boxes_list:
        return []
    classifier.eval()
    crop_size = crop_size or classifier.config.crop_size
    results: list[dict[str, Any]] = []
    for start in range(0, len(boxes_list), batch_size):
        chunk = boxes_list[start:start + batch_size]
        tensors = torch.stack([crop_to_tensor(image, b, crop_size, margin) for b in chunk], dim=0)
        probs = torch.softmax(classifier(tensors), dim=1)
        conf, pred = probs.max(dim=1)
        for i in range(len(chunk)):
            results.append({
                "label": int(pred[i].item()),
                "prob": float(conf[i].item()),
                "probs": [round(float(v), 5) for v in probs[i].tolist()],
            })
    return results


@torch.no_grad()
def reclassify_detections(
    image: Image.Image,
    det: dict[str, Any],
    classifier: CropClassifier,
    crop_size: int | None = None,
    score_thresh: float = 0.0,
    max_detections: int | None = None,
) -> dict[str, torch.Tensor]:
    """把单前景类检测器的输出（boxes/scores）重分类为多类别检测结果。

    最终分数 = 检测器前景分数 × 分类概率，再按分数降序排列。
    """
    boxes = det["boxes"]
    scores = det["scores"]
    if boxes.numel() == 0:
        return {"boxes": boxes, "scores": scores, "labels": torch.zeros((0,), dtype=torch.long)}
    cls = classify_boxes(image, boxes, classifier, crop_size=crop_size)
    labels = torch.tensor([c["label"] for c in cls], dtype=torch.long)
    probs = torch.tensor([c["prob"] for c in cls], dtype=torch.float32)
    final_scores = scores.cpu().float() * probs
    keep = final_scores >= score_thresh
    boxes, labels, final_scores = boxes[keep], labels[keep], final_scores[keep]
    order = final_scores.argsort(descending=True)
    if max_detections is not None:
        order = order[:max_detections]
    return {"boxes": boxes[order], "scores": final_scores[order], "labels": labels[order]}


def load_classifier(checkpoint_path: str | Path) -> tuple[CropClassifier, dict[str, Any]]:
    ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    model = CropClassifier(CropClassifierConfig.from_dict(ckpt.get("config", {})))
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


# ---------------------------------------------------------------------------
# 训练
# ---------------------------------------------------------------------------

def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_classifier(
    data_dir: str | Path,
    output_path: str | Path,
    epochs: int = 12,
    batch_size: int = 64,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    crop_size: int = 64,
    width: int = 24,
    dropout: float = 0.15,
    seed: int = 42,
    threads: int | None = None,
) -> dict[str, Any]:
    """训练裁剪分类器并保存检查点，返回训练历史与最佳验证准确率。"""
    _seed_everything(seed)
    if threads:
        torch.set_num_threads(int(threads))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    train_ds = CropDataset(data_dir, "train", crop_size=crop_size, augment=True, seed=seed)
    val_ds = CropDataset(data_dir, "val", crop_size=crop_size, augment=False)
    n_train = len(train_ds)
    drop_last = n_train > batch_size and (n_train % batch_size) < 2  # 避免训练末批只有 1 个样本导致 BatchNorm 报错
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0,
                              generator=torch.Generator().manual_seed(seed), drop_last=drop_last)
    val_loader = DataLoader(val_ds, batch_size=max(batch_size, 128), shuffle=False, num_workers=0)

    cfg = CropClassifierConfig(num_classes=len(CLASS_NAMES), crop_size=crop_size, width=width, dropout=dropout)
    model = CropClassifier(cfg)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    history: list[dict[str, Any]] = []
    best_acc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    t0 = time.time()
    print(f"[classifier] 样本: train={len(train_ds)}, val={len(val_ds)} | crop={crop_size}x{crop_size} | "
          f"参数量: {n_params/1e6:.3f}M | epochs={epochs}")
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        n_steps = 0
        correct = 0
        seen = 0
        ep_t = time.time()
        for x, y in train_loader:
            logits = model(x)
            loss = F.cross_entropy(logits, y, label_smoothing=0.05)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.detach())
            n_steps += 1
            correct += int((logits.argmax(1) == y).sum().item())
            seen += int(y.numel())
        scheduler.step()
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for x, y in val_loader:
                val_correct += int((model(x).argmax(1) == y).sum().item())
                val_total += int(y.numel())
        val_acc = val_correct / max(1, val_total)
        entry = {
            "epoch": epoch, "train_loss": round(running_loss / max(1, n_steps), 4),
            "train_acc": round(correct / max(1, seen), 4), "val_acc": round(val_acc, 4),
            "lr": float(optimizer.param_groups[0]["lr"]), "seconds": round(time.time() - ep_t, 2),
        }
        history.append(entry)
        if val_acc > best_acc:
            best_acc = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"  epoch {epoch:2d}/{epochs} | train loss {entry['train_loss']:.4f} acc {entry['train_acc']:.3f} | "
              f"val acc {val_acc:.3f} | {entry['seconds']:.1f}s{' *' if val_acc >= best_acc else ''}", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    ckpt = {
        "model_state": model.state_dict(),
        "config": cfg.to_dict(),
        "classes": list(CLASS_NAMES),
        "crop_size": int(crop_size),
        "best_val_acc": float(best_acc),
        "history": history,
        "train_config": {"data_dir": str(data_dir), "epochs": epochs, "batch_size": batch_size, "lr": lr, "seed": seed},
    }
    torch.save(ckpt, output_path)
    with output_path.with_name(output_path.stem + "_history.json").open("w", encoding="utf-8") as f:
        json.dump({"params": n_params, "best_val_acc": best_acc, "total_seconds": round(time.time() - t0, 1), "epochs": history},
                  f, ensure_ascii=False, indent=2)
    print(f"[classifier] 完成，用时 {time.time() - t0:.1f}s，最佳 val acc={best_acc:.4f}，权重：{output_path}")
    return {"best_val_acc": best_acc, "history": history, "params": n_params, "checkpoint": str(output_path)}
