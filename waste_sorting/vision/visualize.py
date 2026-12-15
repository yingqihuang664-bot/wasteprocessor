"""检测/抓取结果可视化：在图像上绘制检测框、类别、抓取点与抓取顺序。"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from ..config import MATERIALS


def _get_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/msyhbd.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/System/Library/Fonts/PingFang.ttc",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def draw_detections(
    image: Image.Image,
    detections: list[dict[str, Any]],
    picks: list[dict[str, Any]] | None = None,
    title: str | None = None,
    draw_unpicked: bool = True,
) -> Image.Image:
    """在 PIL 图像上绘制检测结果与机器人抓取序列。

    detections: analyze_detection 输出列表（class, score, box, grasp, flags, ...）
    picks: schedule_picks 输出的 picks（含 pick_id, box, grasp, class_zh）
    """
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img, "RGBA")
    w, h = img.size
    scale = max(0.75, w / 640.0)
    font = _get_font(max(12, int(15 * scale)))
    small_font = _get_font(max(11, int(13 * scale)))
    line_w = max(2, int(round(3 * scale)))

    def mat_color(cls: str) -> tuple[int, int, int]:
        return MATERIALS[cls].display_color

    picks = picks or []
    picked_boxes: list[tuple[int, int, int, int]] = []
    for p in picks:
        b = p["box"]
        picked_boxes.append((int(b[0]), int(b[1]), int(b[2]), int(b[3])))

    def overlaps_pick(box: list[float]) -> bool:
        return any(abs(box[0] - b[0]) < 2 and abs(box[1] - b[1]) < 2 for b in picked_boxes)

    # 先画未抓取/残余目标（细线、稍淡）
    if draw_unpicked:
        for d in detections:
            if overlaps_pick(d["box"]):
                continue
            x1, y1, x2, y2 = [int(round(v)) for v in d["box"]]
            col = mat_color(d["class"])
            draw.rectangle([x1, y1, x2, y2], outline=col + (170,), width=max(1, line_w - 1))
            tag = f"{d['class_zh']} {d['score']:.2f}"
            if d.get("flags"):
                tag += f" · {'/'.join(d['flags'][:1])}"
            tb = draw.textbbox((0, 0), tag, font=small_font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            ty = y1 - th - 7 if y1 - th - 7 > 0 else y1 + 2
            draw.rectangle([x1, ty, x1 + tw + 8, ty + th + 6], fill=(20, 20, 20, 165))
            draw.text((x1 + 4, ty + 2), tag, font=small_font, fill=(240, 240, 240, 255))

    # 再画被抓取目标（粗线、编号抓取点）
    for d in detections:
        if not overlaps_pick(d["box"]):
            continue
        pick = next(p for p in picks if abs(p["box"][0] - d["box"][0]) < 2 and abs(p["box"][1] - d["box"][1]) < 2)
        x1, y1, x2, y2 = [int(round(v)) for v in d["box"]]
        col = mat_color(d["class"])
        draw.rectangle([x1, y1, x2, y2], outline=col + (255,), width=line_w)
        tag = f"{d['class_zh']} {d['score']:.2f}"
        tb = draw.textbbox((0, 0), tag, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = y1 - th - 10 if y1 - th - 10 > 0 else y1 + 2
        draw.rectangle([x1, ty, x1 + tw + 10, ty + th + 8], fill=col + (255,))
        draw.text((x1 + 5, ty + 2), tag, font=font, fill=_text_rgb_on(col))

        gx, gy = [int(round(v)) for v in d["grasp"]]
        r = max(11, int(14 * scale))
        draw.ellipse([gx - r - 2, gy - r - 2, gx + r + 2, gy + r + 2], fill=(255, 255, 255, 255))
        draw.ellipse([gx - r, gy - r, gx + r, gy + r], fill=col + (255,))
        num = str(pick["pick_id"])
        nb = draw.textbbox((0, 0), num, font=font)
        draw.text((gx - (nb[2] - nb[0]) / 2 - nb[0], gy - (nb[3] - nb[1]) / 2 - nb[1]), num,
                  font=font, fill=_text_rgb_on(col))
        # 抓取点十字准星
        draw.line([(gx - r - 7, gy), (gx - r + 2, gy)], fill=col + (255,), width=2)
        draw.line([(gx + r - 2, gy), (gx + r + 7, gy)], fill=col + (255,), width=2)

    # 顶部信息条
    if title:
        tb = draw.textbbox((0, 0), title, font=small_font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        draw.rectangle([0, 0, min(w, tw + 18), th + 12], fill=(16, 16, 16, 190))
        draw.text((8, 4), title, font=small_font, fill=(250, 250, 250, 255))
    return img


def _text_rgb_on(rgb: tuple[int, int, int]) -> tuple[int, int, int, int]:
    r, g, b = [c / 255.0 for c in rgb]
    def f(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    lum = 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b)
    return (255, 255, 255, 255) if lum < 0.42 else (25, 25, 25, 255)


def draw_ground_truth(image: Image.Image, annotations: list[dict[str, Any]], classes: tuple[str, ...]) -> Image.Image:
    """绘制数据集真值框（用于数据集预览）。"""
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img, "RGBA")
    font = _get_font(14)
    for ann in annotations:
        cls = classes[int(ann["category_id"])]
        col = MATERIALS[cls].display_color
        x, y, w, h = ann["bbox"]
        x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
        draw.rectangle([x1, y1, x2, y2], outline=col + (255,), width=2)
        tag = MATERIALS[cls].zh
        tb = draw.textbbox((0, 0), tag, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = y1 - th - 8 if y1 - th - 8 > 0 else y1 + 2
        draw.rectangle([x1, ty, x1 + tw + 8, ty + th + 6], fill=col + (255,))
        draw.text((x1 + 4, ty + 1), tag, font=font, fill=_text_rgb_on(col))
    return img


def make_preview_grid(
    image_paths: list[Path],
    out_path: str | Path,
    cols: int = 4,
    tile: int = 320,
    annotate_fn=None,
) -> Path:
    """把若干图像拼成网格预览图。"""
    from PIL import ImageOps

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = (len(image_paths) + cols - 1) // cols
    grid = Image.new("RGB", (cols * tile, rows * tile), (24, 24, 24))
    for i, p in enumerate(image_paths):
        img = Image.open(p).convert("RGB")
        if annotate_fn is not None:
            img = annotate_fn(img)
        img = ImageOps.fit(img, (tile, tile), method=Image.LANCZOS)
        grid.paste(img, ((i % cols) * tile, (i // cols) * tile))
    grid.save(out_path, quality=93)
    return out_path
