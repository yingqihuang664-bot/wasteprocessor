"""FCOS 训练损失：Sigmoid Focal 分类损失 + GIoU 回归损失 + 中心度损失。"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from .box_ops import giou_loss


def sigmoid_focal_loss(logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.25, gamma: float = 2.0) -> torch.Tensor:
    """逐元素 sigmoid focal loss（未归约）。"""
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p = torch.sigmoid(logits)
    p_t = p * targets + (1.0 - p) * (1.0 - targets)
    alpha_t = alpha * targets + (1.0 - alpha) * (1.0 - targets)
    return alpha_t * (1.0 - p_t).pow(gamma) * ce


def _level_locations(h: int, w: int, stride: int, device: torch.device) -> torch.Tensor:
    ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) * stride
    xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) * stride
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)  # (HW, 2)


def fcos_loss(
    outputs: dict[str, Any],
    gt_boxes: list[torch.Tensor],
    gt_labels: list[torch.Tensor],
    reg_weight: float = 2.0,
    ctr_weight: float = 1.0,
    cls_weight: float = 1.0,
) -> dict[str, Any]:
    """计算一个 batch 的 FCOS 总损失与各分量。

    gt_boxes: list of (N_i, 4) xyxy，坐标为网络输入像素；
    gt_labels: list of (N_i,) 类别下标（0..C-1）。
    """
    cls_levels = outputs["cls"]
    reg_levels = outputs["reg"]
    ctr_levels = outputs["ctr"]
    strides = outputs["strides"]
    size_ranges = outputs["size_ranges"]
    batch_size = cls_levels[0].shape[0]
    device = cls_levels[0].device

    cls_sum = torch.zeros((), device=device)
    reg_sum = torch.zeros((), device=device)
    ctr_sum = torch.zeros((), device=device)
    num_pos = 0

    for lvl, (stride, (lo, hi)) in enumerate(zip(strides, size_ranges)):
        cls_l, reg_l, ctr_l = cls_levels[lvl], reg_levels[lvl], ctr_levels[lvl]
        b, c, h, w = cls_l.shape
        hw = h * w
        locs = _level_locations(h, w, stride, device)  # (HW, 2)

        cls_flat = cls_l.permute(0, 2, 3, 1).reshape(b, hw, c)
        reg_flat = reg_l.permute(0, 2, 3, 1).reshape(b, hw, 4)
        ctr_flat = ctr_l.reshape(b, hw)

        pos_mask = torch.zeros((b, hw), dtype=torch.bool, device=device)
        matched_boxes = torch.zeros((b, hw, 4), dtype=torch.float32, device=device)
        matched_ltrb = torch.zeros((b, hw, 4), dtype=torch.float32, device=device)
        matched_labels = torch.zeros((b, hw), dtype=torch.long, device=device)

        for i in range(batch_size):
            boxes = gt_boxes[i].to(device=device, dtype=torch.float32)
            labels = gt_labels[i].to(device=device, dtype=torch.long)
            if boxes.numel() == 0:
                continue
            boxes = boxes.clamp(min=0)
            l = locs[:, 0:1] - boxes[:, 0].unsqueeze(0)          # (HW, G)
            t = locs[:, 1:2] - boxes[:, 1].unsqueeze(0)
            r = boxes[:, 2].unsqueeze(0) - locs[:, 0:1]
            bt = boxes[:, 3].unsqueeze(0) - locs[:, 1:2]
            ltrb = torch.stack([l, t, r, bt], dim=-1)             # (HW, G, 4)
            min_d = ltrb.min(dim=-1).values
            max_d = ltrb.max(dim=-1).values
            in_range = (max_d > lo) & (max_d <= hi)
            cand = (min_d > 0) & in_range
            if not cand.any():
                continue
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            inf = torch.full_like(areas, float("inf"))
            cand_areas = torch.where(cand, areas.unsqueeze(0), inf.unsqueeze(0))
            best_area, best_g = cand_areas.min(dim=1)
            pos = torch.isfinite(best_area)
            if not pos.any():
                continue
            pos_idx = pos.nonzero(as_tuple=False).squeeze(1)
            g_idx = best_g[pos_idx]
            pos_mask[i, pos_idx] = True
            matched_boxes[i, pos_idx] = boxes[g_idx]
            matched_ltrb[i, pos_idx] = ltrb[pos_idx, g_idx]
            matched_labels[i, pos_idx] = labels[g_idx]

        # 分类目标：正样本位置对应类别为 1，其余全 0
        target_cls = torch.zeros_like(cls_flat)
        flat_pos = pos_mask.reshape(-1).nonzero(as_tuple=False).squeeze(1)
        if flat_pos.numel() > 0:
            b_idx = flat_pos // hw
            loc_idx = flat_pos % hw
            target_cls[b_idx, loc_idx, matched_labels[b_idx, loc_idx]] = 1.0
            cls_sum = cls_sum + sigmoid_focal_loss(cls_flat.reshape(-1, c), target_cls.reshape(-1, c)).sum()

            pos_reg = reg_flat[b_idx, loc_idx]
            pos_ctr = ctr_flat[b_idx, loc_idx]
            ltrb_t = matched_ltrb[b_idx, loc_idx].clamp(min=1e-3)
            dist = torch.exp(pos_reg.clamp(max=5.0)) * stride
            px, py = locs[loc_idx, 0], locs[loc_idx, 1]
            pred_boxes = torch.stack([px - dist[:, 0], py - dist[:, 1], px + dist[:, 2], py + dist[:, 3]], dim=1)
            reg_sum = reg_sum + giou_loss(pred_boxes, matched_boxes[b_idx, loc_idx]).sum()

            l_t, t_t, r_t, b_t = ltrb_t.unbind(dim=1)
            ct = torch.sqrt(
                (torch.minimum(l_t, r_t) / torch.maximum(l_t, r_t)).clamp(min=0)
                * (torch.minimum(t_t, b_t) / torch.maximum(t_t, b_t)).clamp(min=0)
            )
            ctr_sum = ctr_sum + F.binary_cross_entropy_with_logits(pos_ctr, ct, reduction="sum")
            num_pos += int(flat_pos.numel())
        else:
            cls_sum = cls_sum + sigmoid_focal_loss(cls_flat.reshape(-1, c), target_cls.reshape(-1, c)).sum()

    denom = float(max(num_pos, 1))
    cls_loss = cls_sum / denom
    reg_loss = reg_sum / denom
    ctr_loss = ctr_sum / denom
    total = cls_weight * cls_loss + reg_weight * reg_loss + ctr_weight * ctr_loss
    return {
        "loss": total,
        "cls": cls_loss.detach(),
        "reg": reg_loss.detach(),
        "ctr": ctr_loss.detach(),
        "num_pos": num_pos,
    }
