"""图表绘制（统一风格、色盲友好配色、中文字体回退）。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from .config import CLASS_ZH, MATERIALS, PlantConfig  # noqa: E402

# 分类色板（已通过色觉缺陷相邻对校验，固定顺序使用，不循环）
SERIES_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_COLOR = "#e3e3e3"
AXIS_COLOR = "#cfcfcf"
SURFACE = "#ffffff"

PLANT_MATERIAL_ORDER = ("wood", "plastic", "cardboard", "gypsum", "brick_concrete", "ferrous")
PLANT_MATERIAL_ZH = {
    "wood": "木材", "plastic": "塑料", "cardboard": "纸板",
    "gypsum": "石膏板", "brick_concrete": "砖砼", "ferrous": "铁磁性金属",
}


def _hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def class_color_hex(name: str) -> str:
    return _hex(MATERIALS[name].display_color)


def material_color_hex(name: str) -> str:
    return _hex(MATERIALS[name].display_color)


def setup_style() -> None:
    """配置中文字体与克制的坐标轴风格。"""
    available = {f.name for f in font_manager.fontManager.ttflist}
    for candidate in ("Microsoft YaHei", "Noto Sans SC", "SimHei", "DengXian", "DejaVu Sans"):
        if candidate in available:
            plt.rcParams["font.sans-serif"] = [candidate, "DejaVu Sans"]
            break
    plt.rcParams.update({
        "axes.unicode_minus": False,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": AXIS_COLOR,
        "axes.linewidth": 0.8,
        "axes.titlecolor": TEXT_PRIMARY,
        "axes.labelcolor": TEXT_SECONDARY,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "text.color": TEXT_PRIMARY,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "semibold",
        "legend.frameon": False,
        "legend.labelcolor": TEXT_PRIMARY,
        "grid.color": GRID_COLOR,
        "grid.linewidth": 0.7,
        "grid.linestyle": "-",
    })


def _clean_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(AXIS_COLOR)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID_COLOR, linewidth=0.7, linestyle="-")
        ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=9)


def _luminance(hex_color: str) -> float:
    hex_color = hex_color.lstrip("#")
    rgb = [int(hex_color[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def text_color_on(fill_hex: str) -> str:
    return "#ffffff" if _luminance(fill_hex) < 0.42 else "#191919"


def plot_pr_curves(metrics: dict[str, Any], output_path: str | Path) -> Path:
    """绘制测试集各类别 PR 曲线。"""
    setup_style()
    fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=150)
    classes = [c for c in ("wood", "plastic", "cardboard", "gypsum", "brick_concrete") if c in metrics["per_class"]]
    for i, cls in enumerate(classes):
        info = metrics["per_class"][cls]
        r = info["pr_curve"]["recall"]
        p = info["pr_curve"]["precision"]
        ap = info["ap50"]
        label = f"{MATERIALS[cls].zh}  AP@0.5={ap:.3f}" if ap is not None else f"{MATERIALS[cls].zh}  n/a"
        ax.plot(r, p, color=class_color_hex(cls), linewidth=2.0, solid_capstyle="round", solid_joinstyle="round", label=label)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("召回率 Recall")
    ax.set_ylabel("精确率 Precision")
    ax.set_title(f"测试集 PR 曲线（mAP@0.5 = {metrics.get('map50')}）", loc="left")
    _clean_axes(ax, grid_axis="both")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9, handlelength=1.6)
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_training_history(history_path: str | Path, output_path: str | Path) -> Path:
    """绘制训练/验证总损失曲线。"""
    setup_style()
    with Path(history_path).open("r", encoding="utf-8") as f:
        data = json.load(f)
    epochs = [e["epoch"] for e in data["epochs"]]
    train = [e["train"]["loss"] for e in data["epochs"]]
    val = [e["val"]["loss"] for e in data["epochs"]]

    fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=150)
    ax.plot(epochs, train, color=SERIES_COLORS[0], linewidth=2.0, label="训练损失", solid_capstyle="round")
    ax.plot(epochs, val, color=SERIES_COLORS[1], linewidth=2.0, label="验证损失", solid_capstyle="round")
    # 仅标注两条曲线的终点值，避免每个点都堆文字；标签上下错开防止碰撞
    ax.scatter([epochs[-1]], [train[-1]], s=36, color=SERIES_COLORS[0], zorder=3, edgecolors=SURFACE, linewidths=2)
    ax.scatter([epochs[-1]], [val[-1]], s=36, color=SERIES_COLORS[1], zorder=3, edgecolors=SURFACE, linewidths=2)
    ax.annotate(f"训练 {train[-1]:.3f}", (epochs[-1], train[-1]), textcoords="offset points", xytext=(9, -11),
                va="top", fontsize=9, color=TEXT_PRIMARY)
    ax.annotate(f"验证 {val[-1]:.3f}", (epochs[-1], val[-1]), textcoords="offset points", xytext=(9, 9),
                va="bottom", fontsize=9, color=TEXT_PRIMARY)
    best = min(val)
    best_epoch = epochs[val.index(best)]
    if best_epoch != epochs[-1]:
        ax.annotate(f"最佳验证损失 {best:.3f}（第 {best_epoch} 轮）", (best_epoch, best),
                    textcoords="offset points", xytext=(0, -22), ha="center", fontsize=8.5, color=TEXT_SECONDARY)
    ax.set_xlabel("训练轮次 Epoch")
    ax.set_ylabel("FCOS 总损失")
    ax.set_title("FCOS-Lite 定位器训练曲线（CPU 从零训练）", loc="left")
    ax.set_xlim(min(epochs) - 0.5, max(epochs) + 2.2)
    y_min, y_max = min(min(train), min(val)), max(max(train), max(val))
    ax.set_ylim(y_min - (y_max - y_min) * 0.10, y_max + (y_max - y_min) * 0.06)
    _clean_axes(ax, grid_axis="y")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_plant_outputs(sim: dict[str, Any], output_path: str | Path, feed_tph: float | None = None) -> Path:
    """绘制产品产量（左）与再生骨料/风选轻质物组成（右）双子图。"""
    setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0), dpi=150, gridspec_kw={"width_ratios": [1.0, 1.25]})

    # ---------- 左图：产品产量（单一系列，蓝色，直接标注数值）
    order = [
        "recycled_aggregate", "fines_product", "light_fraction", "plastic_bin",
        "wood_bin", "cardboard_bin", "gypsum_bin", "recovered_metal",
    ]
    names = [sim["products"][k]["name"] for k in order]
    values = [float(sim["products"][k]["tph"]) for k in order]
    y = list(range(len(order)))[::-1]
    ax1.barh(y, values, height=0.58, color=SERIES_COLORS[0], edgecolor="none", zorder=2)
    max_v = max(values) if values else 1.0
    for yi, v in zip(y, values):
        ax1.text(v + max_v * 0.015, yi, f"{v:.2f} t/h", va="center", fontsize=9, color=TEXT_PRIMARY)
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=9.5)
    ax1.set_xlim(0, max_v * 1.24)
    ax1.set_xlabel("产量（t/h）")
    feed_text = f"入料 {feed_tph:.0f} t/h" if feed_tph else f"入料 {sim['kpis']['feed_tph']:.0f} t/h"
    ax1.set_title(f"各产品产量（{feed_text}）", loc="left")
    _clean_axes(ax1, grid_axis="x")

    # ---------- 右图：两条 100% 堆叠条，组成按物料身份固定配色
    rows = [("recycled_aggregate", "再生骨料"), ("light_fraction", "风选轻质物")]
    materials = list(PLANT_MATERIAL_ORDER)
    y_pos = [1.0, 0.0]
    bar_h = 0.36
    for i, ((key, _label), yy) in enumerate(zip(rows, y_pos)):
        comp: dict[str, float] = sim["products"][key]["composition_pct"]
        left = 0.0
        total = sum(max(comp.get(m, 0.0), 0.0) for m in materials) or 1.0
        for m in materials:
            share = max(comp.get(m, 0.0), 0.0) / total * 100.0
            if share <= 0.01:
                continue
            color = material_color_hex(m)
            ax2.barh([yy], [share], left=left, height=bar_h, color=color, edgecolor=SURFACE, linewidth=2.0, zorder=2)
            if share >= 9.0:
                ax2.text(left + share / 2.0, yy, f"{share:.1f}%", ha="center", va="center",
                         fontsize=8.5, color=text_color_on(color), fontweight="semibold")
            left += share
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([label for _, label in rows], fontsize=10)
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("质量分数（%）")
    ax2.set_title("主要产品的物料组成", loc="left")
    _clean_axes(ax2, grid_axis="x")

    handles = [plt.Rectangle((0, 0), 1, 1, color=material_color_hex(m)) for m in materials]
    labels = [PLANT_MATERIAL_ZH[m] for m in materials]
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=9, bbox_to_anchor=(0.5, -0.02), handlelength=1.2, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_robot_demo_sheet(demo_items: list[dict[str, Any]], output_path: str | Path) -> Path | None:
    """把若干张带抓取序列标注的示例图拼成一张预览图。"""
    if not demo_items:
        return None
    from PIL import Image

    setup_style()
    n = min(len(demo_items), 6)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4.4, rows * 4.7), dpi=130)
    axes_flat = [axes] if rows * cols == 1 else list(axes.flat)
    for ax in axes_flat:
        ax.axis("off")
    for ax, item in zip(axes_flat, demo_items[:n]):
        img = Image.open(item["annotated_path"]).convert("RGB")
        ax.imshow(img)
        ax.set_title(item["title"], fontsize=9.5, loc="left", color=TEXT_PRIMARY)
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out
