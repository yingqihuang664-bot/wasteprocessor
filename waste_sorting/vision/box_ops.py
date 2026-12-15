"""边界框几何运算：IoU、GIoU、NMS、坐标解码（纯 PyTorch 实现）。"""
from __future__ import annotations

import torch


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """两组 xyxy 框之间的 IoU 矩阵，形状 (N, M)。"""
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return boxes1.new_zeros((boxes1.shape[0], boxes2.shape[0]))
    lt = torch.max(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)
    union = area1[:, None] + area2[None, :] - inter
    return inter / union.clamp(min=1e-7)


def giou_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """逐框 Generalized IoU 损失（1 - GIoU），返回 (N,)。"""
    lt = torch.max(pred[:, :2], target[:, :2])
    rb = torch.min(pred[:, 2:], target[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, 0] * wh[:, 1]
    area_p = (pred[:, 2] - pred[:, 0]).clamp(min=0) * (pred[:, 3] - pred[:, 1]).clamp(min=0)
    area_t = (target[:, 2] - target[:, 0]).clamp(min=0) * (target[:, 3] - target[:, 1]).clamp(min=0)
    union = area_p + area_t - inter
    iou = inter / union.clamp(min=1e-7)
    lt_c = torch.min(pred[:, :2], target[:, :2])
    rb_c = torch.max(pred[:, 2:], target[:, 2:])
    wh_c = (rb_c - lt_c).clamp(min=0)
    area_c = wh_c[:, 0] * wh_c[:, 1]
    giou = iou - (area_c - union) / area_c.clamp(min=1e-7)
    return 1.0 - giou


def nms(boxes: torch.Tensor, scores: torch.Tensor, iou_threshold: float = 0.45) -> torch.Tensor:
    """贪心非极大值抑制，返回保留的下标（按分数降序）。"""
    if boxes.numel() == 0:
        return torch.zeros((0,), dtype=torch.long, device=boxes.device)
    order = scores.argsort(descending=True)
    keep: list[int] = []
    while order.numel() > 0:
        i = int(order[0].item())
        keep.append(i)
        if order.numel() == 1:
            break
        rest = order[1:]
        ious = box_iou(boxes[i].unsqueeze(0), boxes[rest]).squeeze(0)
        order = rest[ious <= iou_threshold]
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


def nms_per_class(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    iou_threshold: float = 0.45,
) -> torch.Tensor:
    """按类别分别做 NMS，返回保留下标（按分数降序）。"""
    keep_all: list[torch.Tensor] = []
    for cls in labels.unique():
        idx = (labels == cls).nonzero(as_tuple=False).squeeze(1)
        keep = nms(boxes[idx], scores[idx], iou_threshold)
        keep_all.append(idx[keep])
    if not keep_all:
        return torch.zeros((0,), dtype=torch.long, device=boxes.device)
    keep = torch.cat(keep_all)
    return keep[scores[keep].argsort(descending=True)]
