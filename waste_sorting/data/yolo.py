"""把 YOLO 格式的真实标注数据接入本系统。

用法示例（三个 split 分别导入）::

    python -m waste_sorting.cli import-yolo --images datasets/real/images/train \\
        --labels datasets/real/labels/train --split train --out data/custom

类别顺序必须与 ``waste_sorting.config.CLASS_NAMES`` 一致：
    0 wood, 1 plastic, 2 cardboard, 3 gypsum, 4 brick_concrete
导入后即可用 ``--data-dir data/custom`` 训练与评估。
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from PIL import Image

from ..config import CLASS_NAMES, CLASS_ZH

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def import_yolo_split(
    images_dir: str | Path,
    labels_dir: str | Path,
    out_dir: str | Path,
    split: str = "train",
    class_names: tuple[str, ...] = CLASS_NAMES,
    copy_images: bool = True,
) -> dict[str, Any]:
    """导入一个 split 的 YOLO 数据集并写入 annotations/{split}.json 与 dataset.json。"""
    images_dir, labels_dir, out_dir = Path(images_dir), Path(labels_dir), Path(out_dir)
    if not images_dir.is_dir():
        raise FileNotFoundError(f"图像目录不存在：{images_dir}")
    if not labels_dir.is_dir():
        raise FileNotFoundError(f"标注目录不存在：{labels_dir}")
    split = split.strip().lower()
    if split not in ("train", "val", "test"):
        raise ValueError("split 必须是 train / val / test 之一")

    img_out_dir = out_dir / "images" / split
    img_out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "annotations").mkdir(parents=True, exist_ok=True)
    (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    class_counts = {name: 0 for name in class_names}
    skipped_no_label = 0
    ann_id = 1
    image_files = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    if not image_files:
        raise ValueError(f"图像目录中没有可识别的图像文件：{images_dir}")

    for idx, src in enumerate(image_files):
        label_path = labels_dir / f"{src.stem}.txt"
        with Image.open(src) as im:
            width, height = im.size
        if not label_path.exists():
            skipped_no_label += 1
            lines: list[str] = []
        else:
            lines = [ln.strip() for ln in label_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

        fname = f"{split}_{idx:05d}{src.suffix.lower()}"
        dst = img_out_dir / fname
        if copy_images:
            if src.resolve() != dst.resolve():
                shutil.copyfile(src, dst)
        else:
            raise ValueError("当前版本仅支持 copy_images=True（复制图像到输出目录）")
        if label_path.exists():
            shutil.copyfile(label_path, out_dir / "labels" / split / f"{split}_{idx:05d}.txt")

        image_id = idx + 1
        images.append({"id": image_id, "file_name": f"images/{split}/{fname}", "split": split, "width": width, "height": height})
        for line in lines:
            parts = line.split()
            if len(parts) < 5:
                continue
            cid = int(float(parts[0]))
            if cid < 0 or cid >= len(class_names):
                raise ValueError(f"{label_path.name} 中类别编号 {cid} 超出范围（应为 0..{len(class_names)-1}）")
            cx, cy, bw, bh = [float(v) for v in parts[1:5]]
            x1 = max(0.0, (cx - bw / 2.0) * width)
            y1 = max(0.0, (cy - bh / 2.0) * height)
            x2 = min(float(width), (cx + bw / 2.0) * width)
            y2 = min(float(height), (cy + bh / 2.0) * height)
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            annotations.append({
                "id": ann_id, "image_id": image_id, "category_id": cid,
                "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                "area": round((x2 - x1) * (y2 - y1), 1), "iscrowd": 0,
            })
            ann_id += 1
            class_counts[class_names[cid]] += 1

    with (out_dir / "annotations" / f"{split}.json").open("w", encoding="utf-8") as f:
        json.dump({"images": images, "annotations": annotations,
                   "categories": [{"id": i, "name": n, "zh": CLASS_ZH.get(n, n)} for i, n in enumerate(class_names)]},
                  f, ensure_ascii=False)

    # 更新 dataset.json（保留其他 split）
    meta_path = out_dir / "dataset.json"
    if meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
    else:
        meta = {
            "info": {"description": "Custom YOLO dataset", "generator": "waste_sorting.data.yolo",
                     "note": "由 YOLO 格式真实标注数据导入；类别顺序与系统一致。"},
            "classes": [{"id": i, "name": n, "zh": CLASS_ZH.get(n, n)} for i, n in enumerate(class_names)],
            "splits": {}, "counts": {}, "annotations_per_class": {},
        }
    meta["splits"][split] = {"num_images": len(images), "num_objects": len(annotations), "classes": class_counts}
    meta["annotations_per_class"][split] = class_counts
    meta["counts"][split] = len(images)
    for s in ("train", "val", "test"):
        p = out_dir / "annotations" / f"{s}.json"
        if p.exists() and s not in meta["splits"]:
            with p.open("r", encoding="utf-8") as f:
                d = json.load(f)
            meta["counts"][s] = len(d["images"])
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return {"split": split, "num_images": len(images), "num_objects": len(annotations),
            "skipped_images_without_label": skipped_no_label, "classes": class_counts, "out_dir": str(out_dir)}
