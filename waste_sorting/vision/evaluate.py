"""检测模型评估：AP@0.5、PR 曲线、工作点 P/R/F1，并导出供工艺仿真使用的分类召回率。"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from ..config import CLASS_NAMES
from ..data.dataset import DetectionDataset, collate_fn
from .box_ops import box_iou
from .bundle import load_inference_bundle
from .classifier import reclassify_detections
from .predict import predict_batch_dataset


def _average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    """全点插值 AP（与 VOC2010+ / COCO 面积法一致）。"""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def scale_boxes_to_original(boxes: torch.Tensor, orig_size: tuple[int, int], input_size: int) -> torch.Tensor:
    """把网络输入坐标系下的 xyxy 框换算回原始图像像素坐标。"""
    out = boxes.clone().float()
    if out.numel() > 0:
        w, h = orig_size
        out[:, [0, 2]] *= w / float(input_size)
        out[:, [1, 3]] *= h / float(input_size)
    return out


def compute_detection_metrics(
    predictions: dict[int, dict[str, torch.Tensor]],
    ground_truth: dict[int, dict[str, torch.Tensor]],
    conf_thresh: float = 0.35,
    iou_thresh: float = 0.5,
    class_names: tuple[str, ...] = CLASS_NAMES,
) -> dict[str, Any]:
    """根据每张图的预测与真值计算检测指标。

    predictions / ground_truth: image_id → {"boxes": (N,4) xyxy, "labels": (N,), 可选 "scores"}
    """
    num_classes = len(class_names)
    per_class: dict[str, Any] = {}

    for cls_id, cls_name in enumerate(class_names):
        # 汇总该类全部预测（按分数降序），用于 AP 与 PR 曲线
        all_preds: list[tuple[float, int, int]] = []
        gt_count = 0
        for img_id, gt in ground_truth.items():
            gt_count += int((gt["labels"] == cls_id).sum().item())
        for img_id, pred in predictions.items():
            if pred["boxes"].numel() == 0:
                continue
            idx = (pred["labels"] == cls_id).nonzero(as_tuple=False).squeeze(1)
            for k in idx.tolist():
                all_preds.append((float(pred["scores"][k]), img_id, k))
        all_preds.sort(key=lambda t: t[0], reverse=True)

        matched_by_image = {
            img_id: np.zeros(int((gt["labels"] == cls_id).sum().item()), dtype=bool)
            for img_id, gt in ground_truth.items()
        }
        tp_flags: list[int] = []
        fp_flags: list[int] = []
        for score, img_id, k in all_preds:
            pred = predictions[img_id]
            gt = ground_truth[img_id]
            box = pred["boxes"][k:k + 1]
            gt_boxes = gt["boxes"][gt["labels"] == cls_id]
            matched = matched_by_image[img_id]
            if gt_boxes.numel() > 0:
                ious = box_iou(box, gt_boxes).squeeze(0).numpy()
                best_j, best_iou = -1, 0.0
                for j in range(len(matched)):
                    if not matched[j] and ious[j] > best_iou:
                        best_iou, best_j = float(ious[j]), j
                hit = best_j >= 0 and best_iou >= iou_thresh
            else:
                hit = False
            if hit:
                matched[best_j] = True
                tp_flags.append(1)
                fp_flags.append(0)
            else:
                tp_flags.append(0)
                fp_flags.append(1)

        if gt_count > 0 and all_preds:
            tp_cum = np.cumsum(tp_flags)
            fp_cum = np.cumsum(fp_flags)
            recall = tp_cum / gt_count
            precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
            ap50 = _average_precision(recall, precision)
            # 101 点插值曲线用于绘图
            grid = np.linspace(0, 1, 101)
            interp_prec = np.interp(grid, recall, precision, left=precision[0] if len(precision) else 0.0, right=0.0)
            curve = {"recall": [round(float(v), 4) for v in grid], "precision": [round(float(v), 4) for v in interp_prec]}
        else:
            ap50 = 0.0 if gt_count > 0 else None
            curve = {"recall": [float(v) for v in np.linspace(0, 1, 101)], "precision": [0.0] * 101}

        # 工作点（score >= conf_thresh）下的 P / R / F1
        matched_op = {img_id: np.zeros(int((gt["labels"] == cls_id).sum().item()), dtype=bool)
                      for img_id, gt in ground_truth.items()}
        tp = fp = 0
        for score, img_id, k in all_preds:
            if score < conf_thresh:
                break
            pred = predictions[img_id]
            gt = ground_truth[img_id]
            gt_boxes = gt["boxes"][gt["labels"] == cls_id]
            matched = matched_op[img_id]
            hit = False
            if gt_boxes.numel() > 0:
                ious = box_iou(pred["boxes"][k:k + 1], gt_boxes).squeeze(0).numpy()
                best_j, best_iou = -1, 0.0
                for j in range(len(matched)):
                    if not matched[j] and ious[j] > best_iou:
                        best_iou, best_j = float(ious[j]), j
                if best_j >= 0 and best_iou >= iou_thresh:
                    matched[best_j] = True
                    hit = True
            if hit:
                tp += 1
            else:
                fp += 1
        fn = gt_count - tp
        precision_op = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall_op = tp / gt_count if gt_count > 0 else 0.0
        f1_op = 2 * precision_op * recall_op / (precision_op + recall_op) if (precision_op + recall_op) > 0 else 0.0
        per_class[cls_name] = {
            "support": gt_count,
            "ap50": None if ap50 is None else round(float(ap50), 4),
            "precision": round(float(precision_op), 4),
            "recall": round(float(recall_op), 4),
            "f1": round(float(f1_op), 4),
            "tp": int(tp), "fp": int(fp), "fn": int(fn),
            "pr_curve": curve,
        }

    valid_aps = [v["ap50"] for v in per_class.values() if v["ap50"] is not None]
    total_tp = sum(v["tp"] for v in per_class.values())
    total_fp = sum(v["fp"] for v in per_class.values())
    total_fn = sum(v["fn"] for v in per_class.values())
    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) > 0 else 0.0
    return {
        "conf_thresh": conf_thresh,
        "iou_thresh": iou_thresh,
        "map50": round(float(np.mean(valid_aps)), 4) if valid_aps else None,
        "precision": round(float(micro_p), 4),
        "recall": round(float(micro_r), 4),
        "f1": round(float(micro_f1), 4),
        "tp": int(total_tp), "fp": int(total_fp), "fn": int(total_fn),
        "per_class": per_class,
    }


def evaluate_model(
    checkpoint: str | Path,
    data_dir: str | Path,
    split: str = "test",
    conf_thresh: float = 0.35,
    iou_thresh: float = 0.5,
    nms_iou: float = 0.45,
    batch_size: int = 8,
    output_json: str | Path | None = None,
    max_images: int | None = None,
) -> dict[str, Any]:
    """在指定 split 上评估模型；若给出 output_json 则写出指标文件。"""
    model, ckpt, classifier = load_inference_bundle(checkpoint)
    is_single_class = bool(ckpt.get("single_class")) or int(ckpt.get("model_config", {}).get("num_classes", 0)) == 1
    if is_single_class and classifier is None:
        raise FileNotFoundError(
            f"{checkpoint} 是单前景类检测器（两阶段模式），但同目录缺少 classifier.pt；"
            "请先运行 train-classifier 或 all"
        )
    input_size = int(ckpt["input_size"])
    dataset = DetectionDataset(data_dir, split, input_size=input_size, augment=False)
    if max_images and max_images < len(dataset):
        dataset.images = dataset.images[:max_images]
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)

    predictions: dict[int, dict[str, torch.Tensor]] = {}
    ground_truth: dict[int, dict[str, torch.Tensor]] = {}
    n_images = 0
    infer_seconds = 0.0
    t0 = time.perf_counter()
    for batch in loader:
        t_inf = time.perf_counter()
        dets = predict_batch_dataset(
            model, batch["images"], batch["orig_sizes"], input_size,
            conf_thresh=0.05, nms_iou=nms_iou,
        )
        infer_seconds += time.perf_counter() - t_inf
        for img_id, det, boxes, labels, path, orig_size in zip(
            batch["image_ids"], dets, batch["boxes"], batch["labels"], batch["paths"], batch["orig_sizes"]
        ):
            if classifier is not None:
                # 两阶段：检测器只给前景框，裁剪原图由 CNN 分类
                with Image.open(path) as pil_img:
                    image = pil_img.convert("RGB")
                det = reclassify_detections(
                    image, det, classifier, crop_size=classifier.config.crop_size,
                    score_thresh=0.05, max_detections=100,
                )
            predictions[img_id] = det
            # 数据集返回的真值框位于网络输入坐标系（input_size×input_size），
            # 而预测框已映射回原始图像坐标系，这里统一换算到原始图像像素再评估。
            gt_boxes = scale_boxes_to_original(boxes, orig_size, input_size)
            ground_truth[img_id] = {"boxes": gt_boxes, "labels": labels}
            n_images += 1
    total_seconds = time.perf_counter() - t0

    metrics = compute_detection_metrics(predictions, ground_truth, conf_thresh=conf_thresh, iou_thresh=iou_thresh)
    metrics.update({
        "split": split,
        "architecture": "two_stage (FCOS-Lite localizer + CropClassifier)" if classifier is not None
        else "single_stage (FCOS-Lite multi-class)",
        "checkpoint": str(checkpoint),
        "data_dir": str(data_dir),
        "num_images": n_images,
        "num_gt": int(sum(len(v["labels"]) for v in ground_truth.values())),
        "input_size": input_size,
        "nms_iou": nms_iou,
        "inference_fps_cpu": round(n_images / max(infer_seconds, 1e-6), 2),
        "inference_seconds": round(infer_seconds, 2),
        "total_seconds": round(total_seconds, 2),
    })

    if output_json:
        out = Path(output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
    return metrics


def robot_recall_from_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """把评估得到的各类别召回率转换为工艺仿真中机器人抓取成功率。"""
    return {name: float(v["recall"]) for name, v in metrics["per_class"].items()}


def format_metrics_table(metrics: dict[str, Any]) -> str:
    lines = [
        f"架构: {metrics.get('architecture', 'n/a')}",
        f"评估集: {metrics['split']} | 图像 {metrics['num_images']} 张 | 目标 {metrics['num_gt']} 个 | "
        f"置信度阈值 {metrics['conf_thresh']} | IoU 阈值 {metrics['iou_thresh']}",
        f"mAP@0.5 = {metrics['map50']} | Precision = {metrics['precision']} | Recall = {metrics['recall']} | F1 = {metrics['f1']}",
        f"CPU 推理速度 ≈ {metrics['inference_fps_cpu']} FPS（{metrics['input_size']}x{metrics['input_size']}）",
        "",
        f"{'类别':<14}{'AP50':>8}{'Precision':>11}{'Recall':>9}{'F1':>8}{'Support':>9}",
    ]
    for name, v in metrics["per_class"].items():
        ap = f"{v['ap50']:.4f}" if v["ap50"] is not None else "  n/a"
        lines.append(f"{name:<14}{ap:>8}{v['precision']:>11.4f}{v['recall']:>9.4f}{v['f1']:>8.4f}{v['support']:>9d}")
    lines.append("")
    lines.append(f"操作点合计: TP={metrics['tp']}  FP={metrics['fp']}  FN={metrics['fn']}")
    return "\n".join(lines)
