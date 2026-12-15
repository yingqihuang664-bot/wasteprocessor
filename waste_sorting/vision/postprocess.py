"""检测模型后处理：解码边界框、按类别 NMS。"""
from __future__ import annotations

from typing import Any

import torch

from .box_ops import nms_per_class


@torch.no_grad()
def decode_predictions(
    outputs: dict[str, Any],
    input_size: int,
    score_thresh: float = 0.05,
    nms_iou: float = 0.45,
    max_detections: int = 100,
    topk_per_level: int = 300,
) -> list[dict[str, torch.Tensor]]:
    """把网络输出解码为每张图的检测结果（坐标位于网络输入像素空间）。

    返回 list[dict]，每个元素包含 boxes (N,4) xyxy、scores (N,)、labels (N,)，
    已按分数降序排列。
    """
    cls_levels, reg_levels, ctr_levels = outputs["cls"], outputs["reg"], outputs["ctr"]
    strides, size_ranges = outputs["strides"], outputs["size_ranges"]
    batch_size = cls_levels[0].shape[0]
    device = cls_levels[0].device

    per_image_boxes: list[list[torch.Tensor]] = [[] for _ in range(batch_size)]
    per_image_scores: list[list[torch.Tensor]] = [[] for _ in range(batch_size)]
    per_image_labels: list[list[torch.Tensor]] = [[] for _ in range(batch_size)]

    for lvl, stride in enumerate(strides):
        cls_l, reg_l, ctr_l = cls_levels[lvl], reg_levels[lvl], ctr_levels[lvl]
        b, _, h, w = cls_l.shape
        hw = h * w
        ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) * stride
        xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) * stride
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        px = xx.reshape(-1)
        py = yy.reshape(-1)

        cls_prob = torch.sigmoid(cls_l.permute(0, 2, 3, 1).reshape(b, hw, -1))
        ctr = torch.sigmoid(ctr_l.reshape(b, hw))
        scores = cls_prob * ctr.unsqueeze(-1)  # (B, HW, C)
        best_score, best_cls = scores.max(dim=-1)  # (B, HW)
        reg_flat = reg_l.permute(0, 2, 3, 1).reshape(b, hw, 4)
        dist = torch.exp(reg_flat.clamp(min=-4.0, max=5.0)) * stride

        for i in range(b):
            mask = best_score[i] > score_thresh
            if not mask.any():
                continue
            idx = mask.nonzero(as_tuple=False).squeeze(1)
            sc = best_score[i, idx]
            if idx.numel() > topk_per_level:
                sc, top = sc.topk(topk_per_level)
                idx = idx[top]
            d = dist[i, idx]
            boxes = torch.stack([px[idx] - d[:, 0], py[idx] - d[:, 1], px[idx] + d[:, 2], py[idx] + d[:, 3]], dim=1)
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, input_size)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, input_size)
            valid = (boxes[:, 2] - boxes[:, 0] >= 1.5) & (boxes[:, 3] - boxes[:, 1] >= 1.5) & (sc > 0.0)
            per_image_boxes[i].append(boxes[valid])
            per_image_scores[i].append(sc[valid])
            per_image_labels[i].append(best_cls[i, idx][valid])

    results: list[dict[str, torch.Tensor]] = []
    for i in range(batch_size):
        empty = {
            "boxes": torch.zeros((0, 4), dtype=torch.float32),
            "scores": torch.zeros((0,), dtype=torch.float32),
            "labels": torch.zeros((0,), dtype=torch.long),
        }
        if not per_image_boxes[i]:
            results.append(empty)
            continue
        boxes = torch.cat(per_image_boxes[i], dim=0)
        scores = torch.cat(per_image_scores[i], dim=0)
        labels = torch.cat(per_image_labels[i], dim=0)
        keep = nms_per_class(boxes, scores, labels, nms_iou)
        keep = keep[:max_detections]
        if keep.numel() == 0:
            results.append(empty)
        else:
            results.append({
                "boxes": boxes[keep].cpu(),
                "scores": scores[keep].cpu(),
                "labels": labels[keep].cpu(),
            })
    return results
