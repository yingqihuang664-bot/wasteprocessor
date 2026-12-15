"""检测数据集加载器（读取 synthetic.py 或同格式的真实标注数据）。"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset

from ..config import CLASS_NAMES

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _to_tensor(image: Image.Image, input_size: int) -> torch.Tensor:
    """PIL RGB → 归一化 CHW 张量（拉伸缩放到正方形输入）。"""
    image = image.convert("RGB").resize((input_size, input_size), Image.BILINEAR)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def letterbox_tensor(image: Image.Image, input_size: int) -> tuple[torch.Tensor, float, tuple[int, int]]:
    """保持长宽比的缩放（上下/左右填充），返回张量、缩放比例与填充偏移。

    用于真实相机图像推理，避免把非 4:3 的图片拉伸变形。
    """
    image = image.convert("RGB")
    w, h = image.size
    scale = min(input_size / w, input_size / h)
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = image.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (input_size, input_size), (114, 114, 114))
    pad_x, pad_y = (input_size - nw) // 2, (input_size - nh) // 2
    canvas.paste(resized, (pad_x, pad_y))
    arr = np.asarray(canvas, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))), scale, (pad_x, pad_y)


class DetectionDataset(Dataset):
    """COCO 风格 JSON 标注 + 图像目录的检测数据集。"""

    def __init__(
        self,
        data_dir: str | Path,
        split: str = "train",
        input_size: int = 320,
        augment: bool = False,
        seed: int = 0,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.input_size = int(input_size)
        self.augment = augment
        ann_path = self.data_dir / "annotations" / f"{split}.json"
        if not ann_path.exists():
            raise FileNotFoundError(f"找不到标注文件：{ann_path}")
        with ann_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        self.images: list[dict[str, Any]] = data["images"]
        self.categories = data.get("categories", [])
        by_image: dict[int, list[dict[str, Any]]] = {img["id"]: [] for img in self.images}
        for ann in data["annotations"]:
            if ann["image_id"] in by_image:
                by_image[ann["image_id"]].append(ann)
        self.annotations_by_image = by_image
        self._rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.images)

    @property
    def num_classes(self) -> int:
        return len(CLASS_NAMES)

    def __getitem__(self, index: int) -> dict[str, Any]:
        info = self.images[index]
        img_path = self.data_dir / info["file_name"]
        image = Image.open(img_path).convert("RGB")
        w, h = image.size
        anns = self.annotations_by_image[info["id"]]

        boxes = []
        labels = []
        for ann in anns:
            x, y, bw, bh = ann["bbox"]
            x1, y1, x2, y2 = max(0.0, x), max(0.0, y), min(float(w), x + bw), min(float(h), y + bh)
            if x2 - x1 < 2.0 or y2 - y1 < 2.0:
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(int(ann["category_id"]))

        if self.augment:
            # 仅使用不改变几何标注一致性的增强：水平翻转 + 颜色扰动 + 轻微噪声
            if self._rng.random() < 0.5:
                image = image.transpose(Image.FLIP_LEFT_RIGHT)
                boxes = [[w - b[2], b[1], w - b[0], b[3]] for b in boxes]
            if self._rng.random() < 0.7:
                image = ImageEnhance.Brightness(image).enhance(self._rng.uniform(0.78, 1.22))
                image = ImageEnhance.Contrast(image).enhance(self._rng.uniform(0.80, 1.20))
                image = ImageEnhance.Color(image).enhance(self._rng.uniform(0.80, 1.20))

        tensor = _to_tensor(image, self.input_size)
        if self.augment and self._rng.random() < 0.4:
            tensor = tensor + torch.randn_like(tensor) * self._rng.uniform(0.01, 0.04)

        sx, sy = self.input_size / w, self.input_size / h
        if boxes:
            boxes_t = torch.tensor(boxes, dtype=torch.float32)
            boxes_t[:, [0, 2]] *= sx
            boxes_t[:, [1, 3]] *= sy
            labels_t = torch.tensor(labels, dtype=torch.long)
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.long)

        return {
            "image": tensor,
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": info["id"],
            "path": str(img_path),
            "orig_size": (w, h),
        }


def collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "images": torch.stack([b["image"] for b in batch], dim=0),
        "boxes": [b["boxes"] for b in batch],
        "labels": [b["labels"] for b in batch],
        "image_ids": [b["image_id"] for b in batch],
        "paths": [b["path"] for b in batch],
        "orig_sizes": [b["orig_size"] for b in batch],
    }


def load_annotation_index(data_dir: str | Path, split: str) -> tuple[dict[int, dict[str, Any]], dict[int, list[dict[str, Any]]]]:
    """返回 (image_id → image, image_id → annotations)。"""
    data_dir = Path(data_dir)
    with (data_dir / "annotations" / f"{split}.json").open("r", encoding="utf-8") as f:
        data = json.load(f)
    images = {img["id"]: img for img in data["images"]}
    anns: dict[int, list[dict[str, Any]]] = {img["id"]: [] for img in data["images"]}
    for ann in data["annotations"]:
        anns.setdefault(ann["image_id"], []).append(ann)
    return images, anns
