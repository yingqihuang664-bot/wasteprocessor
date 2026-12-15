"""统一的推理接口：PIL 图像 → 检测结果（原始图像坐标系）。"""
from __future__ import annotations

from typing import Any

import torch
from PIL import Image

from ..config import CLASS_NAMES
from ..data.dataset import letterbox_tensor, _to_tensor
from .classifier import reclassify_detections
from .model import FCOSLite
from .postprocess import decode_predictions


@torch.no_grad()
def run_detection(
    model: FCOSLite,
    batch_tensor: torch.Tensor,
    input_size: int,
    orig_sizes: list[tuple[int, int]],
    mappings: list[tuple[float, float, float, float]],
    conf_thresh: float = 0.25,
    nms_iou: float = 0.45,
    max_detections: int = 100,
    pre_nms_thresh: float = 0.05,
) -> list[dict[str, torch.Tensor]]:
    """对一批已预处理张量做检测。

    mappings: 每张图的 (sx, sy, pad_x, pad_y)，满足
        x_orig = (x_in - pad_x) / sx,  y_orig = (y_in - pad_y) / sy
    """
    model.eval()
    outputs = model(batch_tensor)
    decoded = decode_predictions(
        outputs, input_size=input_size, score_thresh=pre_nms_thresh,
        nms_iou=nms_iou, max_detections=max_detections,
    )
    results: list[dict[str, torch.Tensor]] = []
    for det, (w, h), (sx, sy, pad_x, pad_y) in zip(decoded, orig_sizes, mappings):
        boxes = det["boxes"].clone().float()
        if boxes.numel() > 0:
            boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - pad_x) / sx).clamp(0, w)
            boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - pad_y) / sy).clamp(0, h)
        keep = det["scores"] >= conf_thresh
        results.append({
            "boxes": boxes[keep],
            "scores": det["scores"][keep],
            "labels": det["labels"][keep],
        })
    return results


def predict_pil(
    model: FCOSLite,
    image: Image.Image,
    input_size: int = 320,
    conf_thresh: float = 0.25,
    nms_iou: float = 0.45,
    max_detections: int = 100,
    letterbox: bool = True,
    classifier: Any | None = None,
    classifier_crop_size: int | None = None,
) -> dict[str, Any]:
    """对单张 PIL 图像推理，返回原始图像坐标下的检测列表与便捷字段。

    classifier: 可选的两阶段裁剪分类器（CropClassifier）。提供时，检测器只负责
        单前景类定位，随后对每个检测框裁剪原图并分类，最终分数 = 前景分数 × 分类概率。
    """
    image = image.convert("RGB")
    w, h = image.size
    if letterbox:
        tensor, scale, (pad_x, pad_y) = letterbox_tensor(image, input_size)
        mapping = (scale, scale, float(pad_x), float(pad_y))
    else:
        tensor = _to_tensor(image, input_size)
        mapping = (input_size / w, input_size / h, 0.0, 0.0)
    det = run_detection(
        model, tensor.unsqueeze(0), input_size, [(w, h)], [mapping],
        conf_thresh=conf_thresh, nms_iou=nms_iou, max_detections=max_detections,
    )[0]
    if classifier is not None:
        # 最终分数 = 前景分数 × 分类概率 ≤ 前景分数，因此先用 conf_thresh 过滤前景不会漏检
        det = reclassify_detections(
            image, det, classifier, crop_size=classifier_crop_size,
            score_thresh=conf_thresh, max_detections=max_detections,
        )
    classes = [CLASS_NAMES[int(i)] for i in det["labels"].tolist()]
    return {
        "boxes": [[float(v) for v in b] for b in det["boxes"].tolist()],
        "scores": [float(s) for s in det["scores"].tolist()],
        "labels": [int(i) for i in det["labels"].tolist()],
        "classes": classes,
        "image_size": (w, h),
    }


def predict_batch_dataset(
    model: FCOSLite,
    images: torch.Tensor,
    orig_sizes: list[tuple[int, int]],
    input_size: int,
    conf_thresh: float = 0.05,
    nms_iou: float = 0.45,
    max_detections: int = 100,
) -> list[dict[str, torch.Tensor]]:
    """对 dataset 预处理后的方形张量 batch 推理（拉伸缩放映射）。"""
    mappings = [(input_size / w, input_size / h, 0.0, 0.0) for (w, h) in orig_sizes]
    return run_detection(
        model, images, input_size, orig_sizes, mappings,
        conf_thresh=conf_thresh, nms_iou=nms_iou, max_detections=max_detections,
    )
