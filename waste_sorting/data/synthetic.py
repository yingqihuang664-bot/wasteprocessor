"""合成建筑垃圾输送带图像数据集生成器。

真实场景中带标注的建筑垃圾图像较难获取，本模块用程序化渲染生成一套
"够用且不平凡"的视觉数据集，用于跑通检测模型的训练、评估与演示：

* 场景：深色橡胶输送带 + 侧边护栏 + 污渍/碎屑 + 光照变化 + 阴影 + 噪声；
* 物料：木材、塑料、纸板、石膏板、砖砼 5 类，每类包含多种子形态与纹理；
* 标注：YOLO 格式 (.txt) + COCO 风格 JSON（含检测框、前景面积、质心抓取点）；
* 划分：train / val / test 按图像划分，随机种子可复现。

如果已有真实标注数据，只要保持相同的目录与 JSON 结构（或自行编写
loader），训练与评估代码无需修改。生成器只依赖 Pillow 与 NumPy。
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from ..config import CLASS_NAMES, CLASS_ZH

LAYER_SIZE = 256
# 各类别在单张图中的期望数量权重（砖砼出现最多，符合实际物料构成）
CLASS_WEIGHTS = (0.20, 0.20, 0.16, 0.16, 0.28)
# 不同粒径的大致像素尺寸范围：砖砼块头最大，纸板/塑料次之，石膏板较薄
SIZE_RANGE_PX = {
    "wood": (60, 165),
    "plastic": (52, 150),
    "cardboard": (62, 168),
    "gypsum": (60, 160),
    "brick_concrete": (60, 176),
}


def _blend(c1: tuple[int, int, int], c2: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    return tuple(int(round(a * (1 - t) + b * t)) for a, b in zip(c1, c2))  # type: ignore[return-value]


def _jitter(rng: random.Random, c: tuple[int, int, int], d: int = 14) -> tuple[int, int, int]:
    return tuple(int(max(0, min(255, v + rng.randint(-d, d)))) for v in c)  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# 单类物料绘制：返回 256x256 RGBA 图层，物体居中、朝向未旋转
# ---------------------------------------------------------------------------

def _draw_wood(rng: random.Random) -> Image.Image:
    layer = Image.new("RGBA", (LAYER_SIZE, LAYER_SIZE), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    cx = cy = LAYER_SIZE // 2

    if rng.random() < 0.72:  # 木板 / 木方
        length = rng.randint(165, 225)
        width = rng.randint(58, 104)
        x0, y0 = cx - length // 2, cy - width // 2
        j = lambda: rng.randint(-6, 6)
        pts = [
            (x0 + j(), y0 + j()),
            (x0 + length + j(), y0 + j()),
            (x0 + length + j(), y0 + width + j()),
            (x0 + j(), y0 + width + j()),
        ]
        palette = [
            (150, 100, 58), (172, 122, 72), (120, 84, 52), (186, 146, 98),
            (128, 112, 96), (104, 74, 50),
        ]
        base = _jitter(rng, rng.choice(palette), 12)
        d.polygon(pts, fill=base + (255,))

        # 木纹
        for _ in range(rng.randint(10, 18)):
            yy = rng.uniform(y0 + 3, y0 + width - 3)
            amp = rng.uniform(0.0, 3.5)
            phase = rng.uniform(0, math.tau)
            line = [
                (x, yy + amp * math.sin((x - x0) / 24.0 + phase))
                for x in range(x0 + 3, x0 + length - 2, 7)
            ]
            col = _blend(base, (40, 25, 12), rng.uniform(0.25, 0.55))
            d.line(line, fill=col + (255,), width=rng.choice([1, 1, 2]))
        # 木节
        for _ in range(rng.randint(0, 3)):
            kx, ky = rng.uniform(x0 + 20, x0 + length - 20), rng.uniform(y0 + 12, y0 + width - 12)
            kr = rng.randint(4, 9)
            d.ellipse([kx - kr * 1.4, ky - kr, kx + kr * 1.4, ky + kr],
                      outline=_blend(base, (45, 25, 10), 0.65) + (255,), width=2)
            d.ellipse([kx - kr * 0.5, ky - kr * 0.35, kx + kr * 0.5, ky + kr * 0.35],
                      fill=_blend(base, (45, 25, 10), 0.55) + (255,))
        # 端部裂纹
        if rng.random() < 0.6:
            ex = rng.choice([x0 + 2, x0 + length - 2])
            ey = rng.uniform(y0 + 8, y0 + width - 8)
            d.line([(ex, ey), (ex + rng.randint(-22, 22), ey + rng.uniform(-5, 5))],
                   fill=(35, 22, 12, 255), width=1)
        # 钉子 / 油漆残迹 / 端头金属件
        if rng.random() < 0.35:
            for nx in (x0 + 14, x0 + length - 14):
                ny = rng.uniform(y0 + 12, y0 + width - 12)
                d.ellipse([nx - 2, ny - 2, nx + 2, ny + 2], fill=(60, 60, 62, 255))
        if rng.random() < 0.3:
            px = rng.uniform(x0 + 20, x0 + length - 50)
            py = rng.uniform(y0 + 8, y0 + width - 24)
            paint = rng.choice([(54, 118, 96), (56, 92, 150), (190, 186, 170)])
            d.rectangle([px, py, px + rng.randint(18, 48), py + rng.randint(8, 18)],
                        fill=_blend(base, paint, 0.55) + (255,))
        # 端面深色
        d.line([(x0, y0), (x0, y0 + width)], fill=_blend(base, (30, 20, 10), 0.5) + (255,), width=3)
    else:  # 不规则木块
        n = rng.randint(7, 10)
        pts = []
        for i in range(n):
            ang = math.tau * i / n + rng.uniform(-0.2, 0.2)
            r = rng.uniform(62, 96)
            pts.append((cx + r * math.cos(ang) * 1.15, cy + r * math.sin(ang) * 0.8))
        base = _jitter(rng, rng.choice([(146, 100, 60), (170, 128, 80), (118, 86, 56)]), 10)
        d.polygon(pts, fill=base + (255,))
        for _ in range(rng.randint(7, 12)):
            y = rng.uniform(cy - 55, cy + 55)
            x1 = rng.uniform(cx - 75, cx - 15)
            x2 = rng.uniform(cx + 15, cx + 75)
            d.line([(x1, y), ((x1 + x2) / 2, y + rng.uniform(-5, 5)), (x2, y)],
                   fill=_blend(base, (40, 25, 12), rng.uniform(0.3, 0.55)) + (255,), width=rng.choice([1, 2]))
    return layer


def _draw_plastic(rng: random.Random) -> Image.Image:
    layer = Image.new("RGBA", (LAYER_SIZE, LAYER_SIZE), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    cx = cy = LAYER_SIZE // 2
    kind = rng.choice(["bottle", "bottle", "film", "crushed"])
    palette = [
        (44, 124, 200), (72, 172, 222), (236, 242, 246), (44, 160, 112),
        (206, 66, 66), (240, 172, 48), (150, 86, 182), (30, 40, 52),
    ]
    col = _jitter(rng, rng.choice(palette), 10)

    if kind == "bottle":
        w = rng.randint(58, 88)
        h = rng.randint(150, 204)
        x0, y0 = cx - w // 2, cy - h // 2
        alpha = rng.randint(190, 245)
        d.rounded_rectangle([x0, y0 + 26, x0 + w, y0 + h], radius=min(w // 3, 26), fill=col + (alpha,))
        neck_w = rng.randint(26, 38)
        d.rectangle([cx - neck_w // 2, y0 + 4, cx + neck_w // 2, y0 + 32], fill=col + (alpha,))
        # 瓶盖
        cap_col = _jitter(rng, rng.choice([(220, 220, 224), (40, 90, 170), (200, 60, 50), (60, 150, 90)]), 10)
        d.rounded_rectangle([cx - neck_w // 2 - 3, y0 - 6, cx + neck_w // 2 + 3, y0 + 12], radius=3,
                            fill=cap_col + (255,))
        # 标签带
        label_y = y0 + int(h * 0.44)
        label_col = _blend(col, rng.choice([(250, 250, 250), (240, 220, 90), (230, 90, 70)]), 0.55)
        d.rectangle([x0 + 2, label_y, x0 + w - 2, label_y + rng.randint(28, 44)], fill=label_col + (alpha,))
        for k in range(rng.randint(2, 4)):
            ly = label_y + 7 + k * 8
            d.line([(x0 + 12, ly), (x0 + w - 14, ly)], fill=_blend(label_col, (40, 40, 40), 0.5) + (alpha,), width=2)
        # 纵向高光与瓶身筋线
        d.rounded_rectangle([x0 + 8, y0 + 40, x0 + 17 + rng.randint(0, 6), y0 + h - 14], radius=4,
                            fill=_blend(col, (255, 255, 255), 0.55) + (alpha,))
        for k in range(rng.randint(3, 6)):
            ry = y0 + 36 + k * 9
            d.line([(x0 + w - 12, ry), (x0 + w - 3, ry)], fill=_blend(col, (0, 0, 0), 0.25) + (alpha,), width=2)
    elif kind == "film":  # 塑料袋 / 薄膜 / 包装膜
        n = rng.randint(10, 14)
        pts = []
        for i in range(n):
            ang = math.tau * i / n + rng.uniform(-0.15, 0.15)
            rx, ry = rng.uniform(70, 112), rng.uniform(58, 98)
            pts.append((cx + rx * math.cos(ang), cy + ry * math.sin(ang)))
        alpha = rng.randint(150, 215)
        d.polygon(pts, fill=col + (alpha,))
        # 褶皱与高光
        for _ in range(rng.randint(5, 9)):
            p1 = (cx + rng.uniform(-75, 75), cy + rng.uniform(-60, 60))
            p2 = (p1[0] + rng.uniform(-55, 55), p1[1] + rng.uniform(-40, 40))
            p3 = (p2[0] + rng.uniform(-30, 30), p2[1] + rng.uniform(-30, 30))
            ink = _blend(col, (255, 255, 255), rng.uniform(0.35, 0.65)) if rng.random() < 0.6 \
                else _blend(col, (0, 0, 0), rng.uniform(0.2, 0.4))
            d.line([p1, p2, p3], fill=ink + (min(255, alpha + 25),), width=rng.choice([2, 3, 4]))
        # 印刷色块
        if rng.random() < 0.55:
            px, py = cx + rng.uniform(-40, 15), cy + rng.uniform(-35, 10)
            pc = rng.choice([(240, 240, 235), (235, 80, 60), (250, 214, 60), (30, 30, 30)])
            d.rounded_rectangle([px, py, px + rng.randint(24, 50), py + rng.randint(16, 32)], radius=4,
                                fill=_blend(col, pc, 0.6) + (min(255, alpha + 20),))
    else:  # 压扁的塑料瓶 / 容器
        w, h = rng.randint(100, 150), rng.randint(70, 118)
        x0, y0 = cx - w // 2, cy - h // 2
        j = lambda: rng.randint(-9, 9)
        pts = [(x0 + j(), y0 + j()), (cx, y0 - rng.randint(0, 8)), (x0 + w + j(), y0 + j()),
               (x0 + w + j(), y0 + h + j()), (cx, y0 + h + rng.randint(0, 7)), (x0 + j(), y0 + h + j())]
        alpha = rng.randint(195, 245)
        d.polygon(pts, fill=col + (alpha,))
        for k in range(rng.randint(4, 8)):
            rx = x0 + 12 + k * (w - 24) // 7
            d.line([(rx, y0 + 10), (rx + rng.randint(-5, 5), y0 + h - 10)],
                   fill=_blend(col, (255, 255, 255), 0.5) + (alpha,), width=rng.choice([2, 3, 5]))
        d.line([(x0 + 6, cy), (x0 + w - 6, cy + rng.uniform(-6, 6))],
               fill=_blend(col, (0, 0, 0), 0.3) + (alpha,), width=2)
        if rng.random() < 0.7:
            cw = rng.randint(16, 24)
            cc = _jitter(rng, rng.choice([(225, 225, 228), (44, 96, 180), (206, 66, 66)]), 8)
            d.rectangle([cx - cw // 2, y0 - 10, cx + cw // 2, y0 + 4], fill=cc + (255,))
    return layer


def _draw_cardboard(rng: random.Random) -> Image.Image:
    layer = Image.new("RGBA", (LAYER_SIZE, LAYER_SIZE), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    cx = cy = LAYER_SIZE // 2
    w = rng.randint(150, 212)
    h = rng.randint(86, 136)
    x0, y0 = cx - w // 2, cy - h // 2
    j = lambda: rng.randint(-5, 5)
    pts = [(x0 + j(), y0 + j()), (x0 + w + j(), y0 + j()),
           (x0 + w + j(), y0 + h + j()), (x0 + j(), y0 + h + j())]
    palette = [(178, 136, 88), (164, 122, 78), (196, 158, 110), (150, 112, 74), (188, 168, 138)]
    base = _jitter(rng, rng.choice(palette), 10)
    d.polygon(pts, fill=base + (255,))

    # 瓦楞纹：横向或纵向
    vertical = rng.random() < 0.5
    step = rng.randint(7, 11)
    if vertical:
        for x in range(x0 + 5, x0 + w - 3, step):
            d.line([(x, y0 + 3), (x + rng.randint(-1, 1), y0 + h - 3)],
                   fill=_blend(base, (60, 40, 20), rng.uniform(0.12, 0.26)) + (255,), width=1)
    else:
        for y in range(y0 + 5, y0 + h - 3, step):
            d.line([(x0 + 3, y), (x0 + w - 3, y + rng.randint(-1, 1))],
                   fill=_blend(base, (60, 40, 20), rng.uniform(0.12, 0.26)) + (255,), width=1)

    # 封箱胶带
    if rng.random() < 0.8:
        tape = _blend(base, (236, 220, 180), 0.62)
        tx = rng.uniform(x0 + 20, x0 + w - 50)
        if rng.random() < 0.45:
            d.rectangle([tx, y0, tx + rng.randint(16, 26), y0 + h], fill=tape + (255,))
        else:
            ty = rng.uniform(y0 + 16, y0 + h - 36)
            d.rectangle([x0, ty, x0 + w, ty + rng.randint(14, 24)], fill=tape + (255,))
        d.line([(x0 + 2, y0 + 2), (x0 + w - 2, y0 + 2)], fill=_blend(base, (50, 35, 20), 0.5) + (255,), width=2)
        d.line([(x0 + 2, y0 + h - 2), (x0 + w - 2, y0 + h - 2)], fill=_blend(base, (50, 35, 20), 0.5) + (255,), width=2)

    # 面单 / 条码
    if rng.random() < 0.75:
        lw, lh = rng.randint(36, 62), rng.randint(24, 40)
        lx = x0 + rng.uniform(10, w - lw - 10)
        ly = y0 + rng.uniform(10, h - lh - 10)
        d.rectangle([lx, ly, lx + lw, ly + lh], fill=(238, 236, 228, 255), outline=(70, 70, 70, 255))
        for k in range(rng.randint(4, 8)):
            bx = lx + 4 + k * (lw - 8) // 8
            d.line([(bx, ly + 4), (bx, ly + lh - 4)], fill=(25, 25, 25, 255), width=rng.choice([1, 2]))
    # 折痕与污渍
    for _ in range(rng.randint(1, 3)):
        fx = rng.uniform(x0 + 15, x0 + w - 15)
        d.line([(fx, y0 + 2), (fx + rng.uniform(-8, 8), y0 + h - 2)],
               fill=_blend(base, (55, 38, 20), 0.35) + (255,), width=2)
    if rng.random() < 0.5:
        sx, sy = rng.uniform(x0 + 15, x0 + w - 25), rng.uniform(y0 + 15, y0 + h - 25)
        d.ellipse([sx, sy, sx + rng.randint(14, 32), sy + rng.randint(10, 22)],
                  fill=_blend(base, (84, 62, 40), 0.45) + (255,))
    return layer


def _draw_gypsum(rng: random.Random) -> Image.Image:
    layer = Image.new("RGBA", (LAYER_SIZE, LAYER_SIZE), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    cx = cy = LAYER_SIZE // 2
    w = rng.randint(158, 214)
    h = rng.randint(86, 138)
    x0, y0 = cx - w // 2, cy - h // 2

    # 切角不规则板
    cut = rng.randint(8, 26)
    pts = [(x0 + cut, y0), (x0 + w - rng.randint(0, cut), y0),
           (x0 + w, y0 + rng.randint(0, cut)), (x0 + w, y0 + h - rng.randint(0, cut)),
           (x0 + w - cut, y0 + h), (x0 + cut, y0 + h),
           (x0, y0 + h - cut), (x0, y0 + cut)]
    palette = [(222, 220, 210), (208, 206, 196), (228, 226, 218), (214, 218, 208),
               (220, 212, 204), (198, 200, 196)]
    base = _jitter(rng, rng.choice(palette), 8)
    d.polygon(pts, fill=base + (255,))

    # 护面纸边（石膏板的典型视觉特征）
    paper = rng.choice([(150, 122, 88), (118, 146, 118), (92, 122, 152), (190, 180, 160), (76, 98, 120)])
    edge = rng.choice(["top", "bottom", "left", "top_bottom"])
    if edge in ("top", "top_bottom"):
        d.rectangle([x0, y0, x0 + w, y0 + rng.randint(6, 11)], fill=paper + (255,))
        d.polygon(pts[:2] + [(x0 + w - cut, y0 + 10), (x0 + cut, y0 + 10)], fill=paper + (255,))
    if edge in ("bottom", "top_bottom"):
        d.polygon([(x0 + cut, y0 + h - 9), (x0 + w - cut, y0 + h - 9), (x0 + w - cut, y0 + h), (x0 + cut, y0 + h)],
                  fill=_blend(paper, base, 0.35) + (255,))
    if edge == "left":
        d.rectangle([x0, y0, x0 + rng.randint(7, 12), y0 + h], fill=paper + (255,))

    # 石膏芯粉质纹理 / 裂纹 / 污渍
    for _ in range(rng.randint(18, 36)):
        px, py = rng.uniform(x0 + 10, x0 + w - 10), rng.uniform(y0 + 12, y0 + h - 10)
        rr = rng.uniform(1.0, 3.2)
        c = _blend(base, (120, 116, 108), rng.uniform(0.2, 0.5)) if rng.random() < 0.6 \
            else _blend(base, (255, 255, 255), 0.4)
        d.ellipse([px - rr, py - rr, px + rr, py + rr], fill=c + (255,))
    if rng.random() < 0.8:
        sx, sy = rng.uniform(x0 + 30, x0 + w - 40), rng.uniform(y0 + 20, y0 + h - 20)
        crack = [(sx, sy)]
        for _ in range(rng.randint(3, 6)):
            crack.append((crack[-1][0] + rng.uniform(10, 28), crack[-1][1] + rng.uniform(-14, 14)))
        d.line(crack, fill=_blend(base, (80, 76, 70), 0.65) + (255,), width=rng.choice([1, 2]))
    if rng.random() < 0.65:  # 脏污 / 水泥残渍
        for _ in range(rng.randint(1, 3)):
            px, py = rng.uniform(x0 + 20, x0 + w - 30), rng.uniform(y0 + 20, y0 + h - 24)
            rx, ry = rng.uniform(8, 24), rng.uniform(6, 16)
            d.ellipse([px - rx, py - ry, px + rx, py + ry], fill=_blend(base, (126, 112, 92), 0.42) + (255,))
    # 板边厚度阴影
    d.line([(x0 + cut, y0 + h), (x0 + w - cut, y0 + h)], fill=_blend(base, (70, 66, 60), 0.55) + (255,), width=2)
    return layer


def _draw_brick_concrete(rng: random.Random) -> Image.Image:
    layer = Image.new("RGBA", (LAYER_SIZE, LAYER_SIZE), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    cx = cy = LAYER_SIZE // 2
    kind = "brick" if rng.random() < 0.45 else "concrete"

    if kind == "brick":
        w = rng.randint(140, 196)
        h = rng.randint(62, 96)
        x0, y0 = cx - w // 2, cy - h // 2
        j = lambda: rng.randint(-5, 5)
        pts = [(x0 + j(), y0 + j()), (x0 + w + j(), y0 + j()),
               (x0 + w + j(), y0 + h + j()), (x0 + j(), y0 + h + j())]
        palette = [(158, 78, 62), (176, 92, 70), (142, 70, 58), (184, 120, 82), (150, 96, 78)]
        base = _jitter(rng, rng.choice(palette), 14)
        d.polygon(pts, fill=base + (255,))
        # 砖孔（烧结空心砖）或凹槽
        n_holes = rng.choice([0, 2, 2, 3])
        if n_holes:
            hw = rng.randint(16, 26)
            for k in range(n_holes):
                hx = x0 + int((k + 0.5) * w / n_holes)
                d.rounded_rectangle([hx - hw // 2, cy - 13, hx + hw // 2, cy + 13], radius=5,
                                    fill=_blend(base, (28, 20, 18), 0.78) + (255,),
                                    outline=_blend(base, (210, 190, 175), 0.35) + (255,), width=2)
        # 砂浆残留
        if rng.random() < 0.7:
            sx = rng.choice([x0 + 6, x0 + w - 30, cx - 20])
            sy = rng.choice([y0 + 4, y0 + h - 20])
            d.rectangle([sx, sy, sx + rng.randint(22, 42), sy + rng.randint(10, 18)],
                        fill=_blend(base, (190, 186, 176), 0.62) + (255,))
        for _ in range(rng.randint(20, 40)):
            px, py = rng.uniform(x0 + 4, x0 + w - 4), rng.uniform(y0 + 4, y0 + h - 4)
            rr = rng.uniform(0.8, 2.4)
            c = _blend(base, (50, 35, 28), 0.55) if rng.random() < 0.5 else _blend(base, (230, 210, 190), 0.4)
            d.ellipse([px - rr, py - rr, px + rr, py + rr], fill=c + (255,))
        if rng.random() < 0.5:  # 掉角 / 裂缝
            cxp = rng.choice([x0 + 3, x0 + w - 3])
            cyp = rng.choice([y0 + 3, y0 + h - 3])
            d.polygon([(cxp, cyp), (cxp + rng.randint(-16, 16), cyp), (cxp, cyp + rng.randint(-16, 16))],
                      fill=(42, 42, 44, 255))
    else:
        n = rng.randint(8, 12)
        pts = []
        for i in range(n):
            ang = math.tau * i / n + rng.uniform(-0.18, 0.18)
            r = rng.uniform(72, 112)
            pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang) * 0.86))
        palette = [(148, 148, 144), (130, 130, 126), (164, 160, 152), (120, 122, 120), (156, 148, 138)]
        base = _jitter(rng, rng.choice(palette), 12)
        d.polygon(pts, fill=base + (255,))
        # 骨料颗粒
        for _ in range(rng.randint(30, 55)):
            px, py = rng.uniform(cx - 88, cx + 88), rng.uniform(cy - 72, cy + 72)
            rr = rng.uniform(1.2, 4.2)
            tone = rng.choice([
                _blend(base, (60, 58, 56), 0.55), _blend(base, (215, 212, 204), 0.5),
                _blend(base, (172, 128, 98), 0.5), _blend(base, (92, 92, 96), 0.45),
            ])
            d.ellipse([px - rr, py - rr * 0.8, px + rr, py + rr * 0.8], fill=tone + (255,))
        # 裂缝与破损面
        if rng.random() < 0.85:
            sx, sy = cx + rng.uniform(-45, 20), cy + rng.uniform(-45, 20)
            crack = [(sx, sy)]
            for _ in range(rng.randint(3, 6)):
                crack.append((crack[-1][0] + rng.uniform(8, 24), crack[-1][1] + rng.uniform(-16, 16)))
            d.line(crack, fill=_blend(base, (35, 35, 38), 0.7) + (255,), width=rng.choice([2, 2, 3]))
        # 局部新鲜断面（颜色偏浅）
        if rng.random() < 0.55:
            a = rng.uniform(0, math.tau)
            p0 = (cx + 30 * math.cos(a), cy + 26 * math.sin(a))
            p1 = (cx + 88 * math.cos(a + 0.35), cy + 72 * math.sin(a + 0.35))
            p2 = (cx + 80 * math.cos(a + 0.75), cy + 64 * math.sin(a + 0.75))
            d.polygon([p0, p1, p2], fill=_blend(base, (196, 192, 184), 0.5) + (255,))
        # 偶发锈迹（混凝土中的钢筋残留）
        if rng.random() < 0.25:
            rx, ry = cx + rng.uniform(-30, 20), cy + rng.uniform(-25, 20)
            d.line([(rx, ry), (rx + rng.randint(16, 34), ry + rng.randint(-10, 10))],
                   fill=(136, 82, 48, 255), width=3)
    return layer


_DRAWERS = {
    "wood": _draw_wood,
    "plastic": _draw_plastic,
    "cardboard": _draw_cardboard,
    "gypsum": _draw_gypsum,
    "brick_concrete": _draw_brick_concrete,
}


# ---------------------------------------------------------------------------
# 场景合成
# ---------------------------------------------------------------------------

def _add_texture_noise(layer: Image.Image, np_rng: np.random.Generator) -> Image.Image:
    arr = np.asarray(layer).astype(np.float32)
    if not arr[..., 3].any():
        return layer
    h, w = arr.shape[:2]
    gain = 1.0 + np_rng.normal(0.0, 0.07, (h, w, 1))
    offset = np_rng.normal(0.0, 7.0, (h, w, 3))
    arr[..., :3] = np.clip(arr[..., :3] * gain + offset, 0, 255)
    return Image.fromarray(arr.astype(np.uint8), "RGBA")


def make_object_image(cls: str, rng: random.Random, np_rng: np.random.Generator, max_dim: int) -> Image.Image:
    """生成单个物料实例（RGBA，已随机旋转并缩放到 max_dim 像素）。"""
    layer = _DRAWERS[cls](rng)
    layer = _add_texture_noise(layer, np_rng)
    angle = rng.uniform(0, 360)
    layer = layer.rotate(angle, resample=Image.BICUBIC, expand=True)
    bbox = layer.getbbox()
    if bbox is None:
        return Image.new("RGBA", (max_dim, max_dim), (0, 0, 0, 0))
    layer = layer.crop(bbox)
    scale = max_dim / max(layer.size)
    new_size = (max(8, int(layer.width * scale)), max(8, int(layer.height * scale)))
    return layer.resize(new_size, Image.LANCZOS)


def _make_background(rng: random.Random, np_rng: np.random.Generator, width: int, height: int) -> tuple[Image.Image, int]:
    base_val = rng.uniform(36, 58)
    yy = np.linspace(-1, 1, height)[:, None] + np.linspace(-1, 1, width)[None, :] * 0.4
    arr = np.empty((height, width, 3), dtype=np.float32)
    for c, off in enumerate((0, 2, 5)):
        arr[..., c] = base_val + off + yy * rng.uniform(5, 14) + np_rng.normal(0, 5.5, (height, width))
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(img, "RGBA")

    # 橡胶带纵向纹理 / 接缝
    for y in range(rng.randint(0, 18), height, rng.randint(16, 30)):
        d.line([(0, y), (width, y + rng.randint(-4, 4))], fill=(0, 0, 0, rng.randint(12, 34)), width=rng.choice([1, 1, 2]))
    if rng.random() < 0.45:  # 皮带横向接头
        x = rng.randint(width // 4, 3 * width // 4)
        d.line([(x, 0), (x + rng.randint(-6, 6), height)], fill=(0, 0, 0, rng.randint(30, 60)), width=3)

    # 侧边护栏
    rail_h = rng.randint(12, 18)
    rail_col = rng.choice([(82, 88, 96), (96, 92, 84), (70, 76, 84), (112, 104, 86)])
    for y0, y1 in ((0, rail_h), (height - rail_h, height)):
        d.rectangle([0, y0, width, y1], fill=_jitter(rng, rail_col, 8) + (255,))
        d.line([(0, y1 if y0 == 0 else y0), (width, y1 if y0 == 0 else y0)],
               fill=(200, 200, 200, 60), width=1)
        for x in range(rng.randint(20, 80), width, rng.randint(90, 140)):
            d.ellipse([x - 3, (y0 + y1) // 2 - 3, x + 3, (y0 + y1) // 2 + 3], fill=(35, 36, 40, 255))

    # 灰尘 / 泥渍 / 水渍
    for _ in range(rng.randint(4, 10)):
        px, py = rng.uniform(0, width), rng.uniform(rail_h + 10, height - rail_h - 10)
        rx, ry = rng.uniform(18, 75), rng.uniform(10, 42)
        col = rng.choice([(96, 84, 68), (76, 72, 68), (58, 54, 50), (120, 108, 90)])
        d.ellipse([px - rx, py - ry, px + rx, py + ry], fill=col + (rng.randint(14, 38),))

    # 小碎屑、粉尘颗粒
    for _ in range(rng.randint(50, 120)):
        px, py = rng.uniform(4, width - 4), rng.uniform(rail_h + 2, height - rail_h - 2)
        rr = rng.uniform(0.8, 3.4)
        col = rng.choice([(150, 146, 138), (118, 112, 102), (86, 80, 72), (170, 160, 142), (62, 58, 54)])
        d.ellipse([px - rr, py - rr * 0.8, px + rr, py + rr * 0.8], fill=col + (rng.randint(90, 190),))

    # 局部照明光斑
    if rng.random() < 0.8:
        lx, ly = rng.uniform(0.2, 0.8) * width, rng.uniform(0.25, 0.75) * height
        radius = rng.uniform(0.35, 0.65) * width
        glow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        gd = ImageDraw.Draw(glow)
        for k in range(3):
            rr = radius * (1 - 0.25 * k)
            a = int(18 - 5 * k)
            gd.ellipse([lx - rr, ly - rr, lx + rr, ly + rr], fill=(255, 246, 226, max(a, 2)))
        glow = glow.filter(ImageFilter.GaussianBlur(radius * 0.25))
        img = Image.alpha_composite(img.convert("RGBA"), glow).convert("RGB")
        d = ImageDraw.Draw(img, "RGBA")
    return img, rail_h


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(ua, 1)


def generate_scene(
    seed: int,
    width: int = 448,
    height: int = 448,
    max_objects: int = 11,
) -> tuple[Image.Image, list[dict[str, Any]]]:
    """生成一张输送带场景图与对应的目标列表。"""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed * 7919 + 17)
    scene, rail_h = _make_background(rng, np_rng, width, height)
    margin_x, margin_y = 8, rail_h + 3
    top_limit = rail_h + 4
    bottom_limit = height - rail_h - 4

    n_target = rng.randint(5, max_objects)
    # 保证每类都有较高出现概率，同时保留随机性
    classes = list(CLASS_NAMES)
    rng.shuffle(classes)
    chosen: list[str] = classes[: rng.randint(3, 5)]
    while len(chosen) < n_target:
        chosen.append(rng.choices(list(CLASS_NAMES), weights=CLASS_WEIGHTS, k=1)[0])
    rng.shuffle(chosen)

    placed: list[tuple[int, int, int, int]] = []
    objects: list[dict[str, Any]] = []
    for cls in chosen:
        lo, hi = SIZE_RANGE_PX[cls]
        obj = None
        box = None
        for _ in range(24):
            max_dim = int(rng.uniform(lo, hi))
            cand = make_object_image(cls, rng, np_rng, max_dim)
            ow, oh = cand.size
            if ow > width - 2 * margin_x or oh > bottom_limit - top_limit:
                continue
            x = rng.randint(margin_x, width - margin_x - ow)
            y = rng.randint(top_limit, bottom_limit - oh)
            b = (x, y, x + ow, y + oh)
            # 控制遮挡程度但保留真实重叠
            if any(_box_iou(b, old) > 0.38 for old in placed):
                continue
            obj, box = cand, b
            break
        if obj is None or box is None:
            continue

        # 柔和投影
        alpha = obj.getchannel("A")
        shadow = Image.new("RGBA", obj.size, (0, 0, 0, 0))
        shadow.putalpha(alpha.point(lambda v: int(v * 0.5)))
        shadow = shadow.filter(ImageFilter.GaussianBlur(rng.uniform(2.5, 4.5)))
        sx = min(max(box[0] + rng.randint(3, 7), 0), width - obj.width)
        sy = min(max(box[1] + rng.randint(3, 7), 0), height - obj.height)
        scene.paste(shadow, (sx, sy), shadow)
        scene.paste(obj, (box[0], box[1]), obj)
        placed.append(box)

        a = np.asarray(alpha)
        visible = a > 40
        ys, xs = np.nonzero(visible)
        if len(xs) == 0:
            continue
        gx = float(box[0] + xs.mean())
        gy = float(box[1] + ys.mean())
        x1, y1, x2, y2 = box
        objects.append({
            "class": cls,
            "bbox": [float(x1), float(y1), float(max(1, x2 - x1)), float(max(1, y2 - y1))],
            "area": float(visible.sum()),
            "grasp": [round(gx, 1), round(gy, 1)],
        })

    # 全局光照不均 + 传感器噪声 + 轻微失焦
    arr = np.asarray(scene).astype(np.float32)
    gx = np.linspace(-1, 1, width)[None, :, None]
    gy = np.linspace(-1, 1, height)[:, None, None]
    shade = 1.0 + rng.uniform(-0.10, 0.10) * gx + rng.uniform(-0.12, 0.12) * gy
    arr = arr * shade + np_rng.normal(0, 3.2, arr.shape)
    scene = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    if rng.random() < 0.75:
        scene = scene.filter(ImageFilter.GaussianBlur(rng.uniform(0.25, 0.55)))

    # 顶层浮尘
    d = ImageDraw.Draw(scene, "RGBA")
    for _ in range(rng.randint(10, 35)):
        px, py = rng.uniform(0, width), rng.uniform(rail_h + 2, height - rail_h - 2)
        rr = rng.uniform(1.0, 3.0)
        col = rng.choice([(190, 184, 172), (120, 114, 104), (70, 64, 58)])
        d.ellipse([px - rr, py - rr, px + rr, py + rr], fill=col + (rng.randint(30, 95),))
    return scene, objects


def generate_dataset(
    output_dir: str | Path,
    num_train: int = 480,
    num_val: int = 80,
    num_test: int = 80,
    image_size: int = 448,
    seed: int = 42,
    max_objects: int = 11,
    overwrite: bool = False,
) -> dict[str, Any]:
    """生成完整数据集并返回元数据。"""
    out = Path(output_dir)
    meta_path = out / "dataset.json"
    if out.exists() and meta_path.exists() and not overwrite:
        raise FileExistsError(f"{out} 已存在数据集；如需重新生成请传入 overwrite=True 或 --overwrite")

    counts = {"train": num_train, "val": num_val, "test": num_test}
    for split in counts:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        (out / "annotations").mkdir(parents=True, exist_ok=True)

    class_to_id = {name: i for i, name in enumerate(CLASS_NAMES)}
    # 不同 split 使用互不相同的种子区间，避免场景泄漏
    split_seed_base = {"train": seed * 100003, "val": seed * 200003 + 7, "test": seed * 300007 + 13}
    summary: dict[str, Any] = {
        "info": {
            "description": "Synthetic construction-waste conveyor scenes (5 classes)",
            "image_size": int(image_size),
            "seed": int(seed),
            "generator": "waste_sorting.data.synthetic",
            "note": "程序化合成数据集，用于演示与联调；接入真实产线请替换为真实标注数据。",
        },
        "classes": [{"id": i, "name": n, "zh": CLASS_ZH[n]} for i, n in enumerate(CLASS_NAMES)],
        "splits": {},
        "counts": counts,
        "annotations_per_class": {},
    }

    for split, n_images in counts.items():
        images: list[dict[str, Any]] = []
        annotations: list[dict[str, Any]] = []
        ann_id = 1
        class_counts = {name: 0 for name in CLASS_NAMES}
        for idx in range(n_images):
            img_seed = split_seed_base[split] + idx
            image, objects = generate_scene(img_seed, image_size, image_size, max_objects=max_objects)
            fname = f"{split}_{idx:05d}.jpg"
            rel_path = f"images/{split}/{fname}"
            image.save(out / rel_path, quality=92, subsampling=1)
            image_id = len(images) + 1
            images.append({
                "id": image_id, "file_name": rel_path, "split": split,
                "width": image_size, "height": image_size,
            })
            yolo_lines: list[str] = []
            for obj in objects:
                cid = class_to_id[obj["class"]]
                x, y, w, h = obj["bbox"]
                annotations.append({
                    "id": ann_id, "image_id": image_id, "category_id": cid,
                    "bbox": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)],
                    "area": round(float(w * h), 1),
                    "foreground_area": round(obj["area"], 1),
                    "grasp": obj["grasp"],
                    "iscrowd": 0,
                })
                ann_id += 1
                class_counts[obj["class"]] += 1
                yolo_lines.append(
                    f"{cid} {(x + w / 2) / image_size:.6f} {(y + h / 2) / image_size:.6f} "
                    f"{w / image_size:.6f} {h / image_size:.6f}"
                )
            label_path = out / "labels" / split / f"{split}_{idx:05d}.txt"
            label_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

        split_json = {"images": images, "annotations": annotations, "categories": summary["classes"]}
        with (out / "annotations" / f"{split}.json").open("w", encoding="utf-8") as f:
            json.dump(split_json, f, ensure_ascii=False)
        summary["splits"][split] = {
            "num_images": len(images),
            "num_objects": len(annotations),
            "classes": class_counts,
        }
        summary["annotations_per_class"][split] = class_counts

    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary
