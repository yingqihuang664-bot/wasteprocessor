"""抓取点估计与异常/风险标记（经典视觉 + 检测结果结合）。

检测模型只给出矩形框；机械手真正需要的是物料前景内部"最稳"的抓取点。
这里用轻量的前景分割得到物料掩膜，再取距离变换的峰值作为抓取点：
    * 与输送带背景颜色差异 → 前景掩膜（Otsu 自适应阈值）
    * 最大连通域 + 形态学开运算去噪
    * 欧氏距离变换峰值 = 离轮廓最远的内部点，夹爪容错率最高
同时根据检测框、掩膜覆盖率与置信度生成异常标记（超大件、细长缠绕、
低置信度、遮挡/重叠等），供机器人决策与人工复核。
"""
from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image

try:  # scipy 为可选加速依赖；缺失时退化为质心抓取点
    from scipy import ndimage
except Exception:  # pragma: no cover
    ndimage = None  # type: ignore[assignment]

from ..config import MATERIALS, material_mass_kg


def _otsu_threshold(values: np.ndarray, nbins: int = 64, vmax: float = 160.0) -> float:
    """一维 Otsu 自适应阈值（颜色距离直方图）。"""
    if values.size == 0:
        return 20.0
    hist, edges = np.histogram(np.clip(values, 0, vmax - 1e-3), bins=nbins, range=(0.0, vmax))
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 20.0
    p = hist / total
    omega = np.cumsum(p)
    idx = np.arange(nbins, dtype=np.float64)
    mu = np.cumsum(p * idx)
    mu_t = mu[-1]
    denom = omega * (1.0 - omega)
    sigma = np.where(denom > 1e-9, (mu_t * omega - mu) ** 2 / np.maximum(denom, 1e-9), -1.0)
    k = int(np.argmax(sigma))
    return float(edges[k + 1])


def estimate_grasp_point(
    image: np.ndarray,
    box: list[float] | tuple[float, ...],
    pad: int = 8,
) -> dict[str, Any]:
    """在检测框内估计前景掩膜与抓取点。

    image: HxWx3 RGB uint8；box: xyxy。
    返回 {grasp: [x, y], foreground_area: px, coverage: 0..1, mask_bbox: [x1,y1,x2,y2]}。
    """
    if image.ndim != 3:
        raise ValueError("image 需为 HxWx3 RGB 数组")
    h, w = image.shape[:2]
    x1, y1, x2, y2 = [int(round(float(v))) for v in box]
    x1, x2 = max(0, min(x1, w - 1)), max(1, min(x2, w))
    y1, y2 = max(0, min(y1, h - 1)), max(1, min(y2, h))
    fallback = [float((x1 + x2) / 2.0), float((y1 + y2) / 2.0)]
    box_area = float(max(1, (x2 - x1) * (y2 - y1)))

    ex1, ey1, ex2, ey2 = max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)
    region = image[ey1:ey2, ex1:ex2].astype(np.float32)
    interior = np.zeros(region.shape[:2], dtype=bool)
    interior[y1 - ey1:y2 - ey1, x1 - ex1:x2 - ex1] = True
    ring = ~interior
    if ring.sum() >= 12:
        bg = np.median(region[ring], axis=0)
    else:
        # 框几乎铺满整张图时，用暗像素作为皮带背景的近似
        flat = region.reshape(-1, 3)
        lum = flat.mean(axis=1)
        bg = np.median(flat[lum <= np.percentile(lum, 25)], axis=0)
    dist = np.linalg.norm(region - bg[None, None, :], axis=-1)

    if ndimage is None:
        return {"grasp": fallback, "foreground_area": box_area, "coverage": 1.0, "mask_bbox": [x1, y1, x2, y2]}

    vals = dist[interior]
    t = _otsu_threshold(vals)
    # 下限避免把皮带噪声当目标，上限避免只保留目标最亮的高光
    threshold = float(np.clip(max(t, 18.0), 18.0, 85.0))
    fg = (dist > threshold) & interior
    fg = ndimage.binary_opening(fg, structure=np.ones((3, 3), dtype=bool), iterations=1)
    fg = ndimage.binary_closing(fg, structure=np.ones((3, 3), dtype=bool), iterations=1)
    fg &= interior

    labeled, n_comp = ndimage.label(fg)
    if n_comp == 0:
        return {"grasp": fallback, "foreground_area": 0.0, "coverage": 0.0, "mask_bbox": [x1, y1, x2, y2]}
    sizes = ndimage.sum(fg, labeled, index=np.arange(1, n_comp + 1))
    max_size = float(np.max(sizes))
    keep_ids = [i + 1 for i, s in enumerate(sizes) if s >= 0.28 * max_size]
    mask = np.isin(labeled, keep_ids)
    area = float(mask.sum())
    coverage = area / box_area
    if area < 0.04 * box_area:
        return {"grasp": fallback, "foreground_area": area, "coverage": round(coverage, 4),
                "mask_bbox": [x1, y1, x2, y2]}

    edt = ndimage.distance_transform_edt(mask)
    gy, gx = np.unravel_index(int(np.argmax(edt)), edt.shape)
    # 距离变换峰值可能落在边界平台；向掩膜质心方向做一次微调，使抓取点更居中
    ys, xs = np.nonzero(mask)
    cy, cx = float(ys.mean()), float(xs.mean())
    gy = int(round(0.6 * gy + 0.4 * cy))
    gx = int(round(0.6 * gx + 0.4 * cx))
    ys2, xs2 = np.nonzero(mask)
    mx1, mx2 = int(xs2.min()) + ex1, int(xs2.max()) + ex1 + 1
    my1, my2 = int(ys2.min()) + ey1, int(ys2.max()) + ey1 + 1
    return {
        "grasp": [float(gx + ex1), float(gy + ey1)],
        "foreground_area": area,
        "coverage": round(float(coverage), 4),
        "mask_bbox": [mx1, my1, mx2, my2],
    }


def _box_aspect(box: list[float]) -> float:
    w = max(1.0, box[2] - box[0])
    h = max(1.0, box[3] - box[1])
    return max(w, h) / min(w, h)


def analyze_detection(
    image: np.ndarray,
    box: list[float],
    class_name: str,
    score: float,
    low_conf: float = 0.45,
    image_width: int | None = None,
) -> dict[str, Any]:
    """结合抓取点估计与几何规则，输出单个检测目标的完整分析结果。"""
    h, w = image.shape[:2]
    image_width = image_width or w
    grasp_info = estimate_grasp_point(image, box)
    mat = MATERIALS[class_name]
    fg_area = float(grasp_info["foreground_area"]) if grasp_info["foreground_area"] > 0 else \
        max(1.0, (box[2] - box[0]) * (box[3] - box[1]) * 0.72)
    mass = material_mass_kg(class_name, fg_area, image_width_px=image_width)

    flags: list[str] = []
    if score < low_conf:
        flags.append("低置信度")
    rel_size = max(box[2] - box[0], box[3] - box[1]) / float(image_width)
    if rel_size > 0.34:  # 视场 1400mm 时约对应 >475mm 的物料
        flags.append("超大件")
    if _box_aspect(box) > 3.6:
        flags.append("细长/疑似缠绕")
    if grasp_info["coverage"] < 0.30 and (box[2] - box[0]) * (box[3] - box[1]) > 400:
        flags.append("遮挡/边界不清")

    return {
        "class": class_name,
        "class_zh": mat.zh,
        "score": round(float(score), 4),
        "box": [round(float(v), 1) for v in box],
        "grasp": [round(float(v), 1) for v in grasp_info["grasp"]],
        "foreground_area": round(float(grasp_info["foreground_area"]), 1),
        "coverage": grasp_info["coverage"],
        "mass_kg": round(float(mass), 3),
        "value_cny": round(float(mass * mat.price_cny_per_t), 2),
        "robot_target": bool(mat.robot_target),
        "priority": int(mat.priority),
        "bin": mat.bin_name,
        "flags": flags,
    }


def mark_overlaps(detections: list[dict[str, Any]], iou_threshold: float = 0.45) -> None:
    """对高度重叠的检测框追加“重叠/重复检测”标记（原地修改）。"""
    def iou(a: list[float], b: list[float]) -> float:
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
        return inter / ua if ua > 0 else 0.0

    for i in range(len(detections)):
        for j in range(i + 1, len(detections)):
            if iou(detections[i]["box"], detections[j]["box"]) > iou_threshold:
                for d in (detections[i], detections[j]):
                    if "重叠/疑似重复" not in d["flags"]:
                        d["flags"].append("重叠/疑似重复")


def analyze_image_array(image: np.ndarray, prediction: dict[str, Any], low_conf: float = 0.45) -> list[dict[str, Any]]:
    """把 predict_pil 的输出转换为带抓取点/质量/异常标记的目标列表。"""
    results = [
        analyze_detection(image, box, cls, score, low_conf=low_conf)
        for box, cls, score in zip(prediction["boxes"], prediction["classes"], prediction["scores"])
    ]
    mark_overlaps(results)
    return results


def pil_to_rgb_array(image: Image.Image) -> np.ndarray:
    return np.asarray(image.convert("RGB"), dtype=np.uint8)
