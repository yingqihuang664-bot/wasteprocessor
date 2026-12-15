"""端到端演示：对测试集图像执行 检测 → 抓取点估计 → 机器人调度 → 标注出图。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

from .config import DEFAULT_DATA_DIR, DEFAULT_OUTPUT_DIR
from .plotting import plot_robot_demo_sheet
from .process.robot import schedule_picks
from .vision.grasp import analyze_image_array, pil_to_rgb_array
from .vision.predict import predict_pil
from .vision.bundle import load_inference_bundle
from .vision.visualize import draw_detections


def _choose_images(data_dir: Path, split: str, num_images: int) -> list[dict[str, Any]]:
    with (data_dir / "annotations" / f"{split}.json").open("r", encoding="utf-8") as f:
        data = json.load(f)
    images = data["images"]
    if not images:
        return []
    num_images = min(num_images, len(images))
    step = max(1, len(images) // num_images)
    chosen = images[::step][:num_images]
    return chosen


def run_demo(
    checkpoint: str | Path,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    split: str = "test",
    num_images: int = 6,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR / "demo",
    conf_thresh: float = 0.35,
    nms_iou: float = 0.45,
    capacity_picks_per_hour: float = 2400.0,
    horizon_seconds: float = 8.0,
    save_json: bool = True,
) -> dict[str, Any]:
    """在数据集的若干张图像上运行完整视觉+机器人分选演示。"""
    model, ckpt, classifier = load_inference_bundle(checkpoint)
    is_single_class = bool(ckpt.get("single_class")) or int(ckpt.get("model_config", {}).get("num_classes", 0)) == 1
    if is_single_class and classifier is None:
        raise FileNotFoundError(
            f"{checkpoint} 是单前景类检测器（两阶段模式），但同目录缺少 classifier.pt；请先训练分类器"
        )
    input_size = int(ckpt["input_size"])
    data_dir = Path(data_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chosen = _choose_images(data_dir, split, num_images)
    if not chosen:
        raise ValueError(f"{data_dir} 的 {split} 划分中没有图像")

    items: list[dict[str, Any]] = []
    sheet_items: list[dict[str, Any]] = []
    for i, info in enumerate(chosen, start=1):
        img_path = data_dir / info["file_name"]
        image = Image.open(img_path).convert("RGB")
        rgb = pil_to_rgb_array(image)
        pred = predict_pil(
            model, image, input_size=input_size, conf_thresh=conf_thresh, nms_iou=nms_iou,
            classifier=classifier, classifier_crop_size=classifier.config.crop_size if classifier else None,
        )
        detections = analyze_image_array(rgb, pred, low_conf=max(0.45, conf_thresh + 0.1))
        schedule = schedule_picks(
            detections, capacity_picks_per_hour=capacity_picks_per_hour, horizon_seconds=horizon_seconds,
            min_confidence=conf_thresh,
        )
        n_pick = len(schedule["picks"])
        title = f"{Path(info['file_name']).name} · 抓取 {n_pick} 件 / 残余 {len(schedule['residual'])} 件 / 异常 {len(schedule['blocked'])} 项"
        annotated = draw_detections(image, detections, picks=schedule["picks"], title=title)
        ann_name = f"demo_{i:02d}_{Path(info['file_name']).stem}.jpg"
        ann_path = out_dir / ann_name
        annotated.save(ann_path, quality=92)

        item = {
            "index": i,
            "image_id": info["id"],
            "file_name": info["file_name"],
            "annotated_file": ann_name,
            "annotated_path": str(ann_path),
            "title": f"#{i} {Path(info['file_name']).stem}：抓取 {n_pick} 件，异常 {len(schedule['blocked'])} 项",
            "detections": detections,
            "schedule": schedule,
        }
        items.append(item)
        sheet_items.append({"annotated_path": str(ann_path), "title": item["title"]})

    sheet_path = plot_robot_demo_sheet(sheet_items, out_dir / "demo_sheet.jpg")
    result = {
        "checkpoint": str(checkpoint),
        "data_dir": str(data_dir),
        "split": split,
        "conf_thresh": conf_thresh,
        "architecture": "two_stage (FCOS-Lite localizer + CropClassifier)" if classifier is not None
        else "single_stage (FCOS-Lite multi-class)",
        "capacity_picks_per_hour": capacity_picks_per_hour,
        "horizon_seconds": horizon_seconds,
        "num_images": len(items),
        "total_detections": int(sum(len(it["detections"]) for it in items)),
        "total_picks": int(sum(len(it["schedule"]["picks"]) for it in items)),
        "total_blocked": int(sum(len(it["schedule"]["blocked"]) for it in items)),
        "items": items,
        "sheet_path": str(sheet_path) if sheet_path else None,
    }
    if save_json:
        with (out_dir / "demo_result.json").open("w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
    return result
