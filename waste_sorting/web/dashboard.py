"""生成自包含的静态运行看板（HTML，内嵌 CSS 与 Base64 图像，无外部依赖）。"""
from __future__ import annotations

import base64
import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from ..config import CLASS_NAMES, MATERIALS

PLANT_MATERIAL_ORDER = ("wood", "plastic", "cardboard", "gypsum", "brick_concrete", "ferrous")
PLANT_MATERIAL_ZH = {
    "wood": "木材", "plastic": "塑料", "cardboard": "纸板",
    "gypsum": "石膏板", "brick_concrete": "砖砼", "ferrous": "铁磁性金属",
}
EQ_FIELD_ZH = {
    "feed_tph": "处理量", "oversize_tph": "筛上量", "undersize_tph": "筛下量",
    "middles_tph": "筛中量", "product_tph": "产物量", "dust_tph": "粉尘量",
    "recovered_tph": "回收铁量", "remaining_ferrous_tph": "残余铁量",
    "light_tph": "轻质物量", "heavy_tph": "重质物量",
}


def _zh_class(name: str) -> str:
    return PLANT_MATERIAL_ZH.get(name, name)


def _eq_detail(eq: dict[str, Any]) -> str:
    parts = []
    for kk, vv in eq.items():
        if kk == "name":
            continue
        label = EQ_FIELD_ZH.get(kk, kk)
        if kk.endswith("_tph") and isinstance(vv, (int, float)):
            parts.append(f"{label} {vv:.3f} t/h")
        else:
            parts.append(f"{label} {vv}")
    return "；".join(parts)


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def _img_data_uri(path: Path) -> str | None:
    if not path.exists():
        return None
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{data}"


def _fig(path: Path, alt: str, caption: str = "") -> str:
    uri = _img_data_uri(path)
    if not uri:
        return ""
    cap = f'<figcaption>{html.escape(caption)}</figcaption>' if caption else ""
    return f'<figure class="figure"><img src="{uri}" alt="{html.escape(alt)}">{cap}</figure>'


def _fmt(v: Any, nd: int = 2) -> str:
    if v is None:
        return "—"
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return html.escape(str(v))


def _dot(cls: str) -> str:
    rgb = MATERIALS[cls].display_color
    return f'<span class="dot" style="background:rgb{rgb}"></span>'


def build_dashboard(
    output_dir: str | Path,
    data_dir: str | Path,
    output_html: str | Path | None = None,
    generated_at: str | None = None,
) -> Path:
    output_dir = Path(output_dir)
    data_dir = Path(data_dir)
    out_html = Path(output_html) if output_html else output_dir / "dashboard.html"

    vision = _load_json(output_dir / "metrics" / "vision_test.json")
    plant = _load_json(output_dir / "plant_report.json")
    demo = _load_json(output_dir / "demo" / "demo_result.json")
    history = _load_json(output_dir / "models" / "detector_history.json")
    clf_history = _load_json(output_dir / "models" / "classifier_history.json")
    dataset = _load_json(data_dir / "dataset.json")
    generated_at = generated_at or datetime.now().strftime("%Y-%m-%d %H:%M")

    sections: list[str] = []

    # ------------------------------------------------------------------ 概览 tiles
    tiles: list[str] = []
    if vision and plant:
        tiles.append(
            f'<div class="tile"><div class="tile-label">视觉检测 mAP@0.5</div>'
            f'<div class="tile-value">{_fmt(vision.get("map50"), 3)}</div>'
            f'<div class="tile-sub">测试集 {vision.get("num_images")} 张 · {vision.get("num_gt")} 个目标 · '
            f'P {_fmt(vision.get("precision"), 3)} / R {_fmt(vision.get("recall"), 3)}</div></div>'
        )
    elif vision:
        tiles.append(
            f'<div class="tile"><div class="tile-label">视觉检测 mAP@0.5</div>'
            f'<div class="tile-value">{_fmt(vision.get("map50"), 3)}</div>'
            f'<div class="tile-sub">测试集 {vision.get("num_images")} 张图像</div></div>'
        )
    if plant:
        k = plant["kpis"]
        tiles.append(
            f'<div class="tile"><div class="tile-label">智能机器人分选</div>'
            f'<div class="tile-value">{k["robot_picks_per_hour"]:,}<span class="unit"> 件/h</span></div>'
            f'<div class="tile-sub">抓取能力利用率 {_fmt(k["robot_capacity_utilization_pct"], 1)}% · '
            f'抓取量 {_fmt(k["robot_picked_mass_tph"], 2)} t/h</div></div>'
        )
        tiles.append(
            f'<div class="tile"><div class="tile-label">再生骨料产量</div>'
            f'<div class="tile-value">{_fmt(k["aggregate_tph"], 2)}<span class="unit"> t/h</span></div>'
            f'<div class="tile-sub">占入料 {_fmt(k["aggregate_share_pct"], 1)}% · 砖砼占比 {_fmt(k["aggregate_brick_concrete_pct"], 1)}%</div></div>'
        )
        tiles.append(
            f'<div class="tile"><div class="tile-label">风选轻质物可燃物纯度</div>'
            f'<div class="tile-value">{_fmt(k["rdf_combustible_purity_pct"], 1)}<span class="unit">%</span></div>'
            f'<div class="tile-sub">产量 {_fmt(k["light_fraction_tph"], 2)} t/h · 惰性杂质 {_fmt(k["rdf_inert_impurity_pct"], 1)}%</div></div>'
        )
    if tiles:
        sections.append('<section class="tiles">' + "".join(tiles) + "</section>")

    # ------------------------------------------------------------------ 视觉检测
    if vision:
        rows = []
        for cls in CLASS_NAMES:
            info = vision["per_class"].get(cls)
            if not info:
                continue
            rows.append(
                "<tr>"
                f'<td class="name">{_dot(cls)}{MATERIALS[cls].zh}</td>'
                f'<td class="num">{_fmt(info["ap50"], 4)}</td>'
                f'<td class="num">{_fmt(info["precision"], 4)}</td>'
                f'<td class="num">{_fmt(info["recall"], 4)}</td>'
                f'<td class="num">{_fmt(info["f1"], 4)}</td>'
                f'<td class="num">{info["support"]}</td>'
                "</tr>"
            )
        table = (
            '<div class="table-wrap"><table><thead><tr><th>类别</th><th class="num">AP@0.5</th>'
            '<th class="num">Precision</th><th class="num">Recall</th><th class="num">F1</th><th class="num">标注数</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>'
        )
        figs = _fig(output_dir / "figures" / "pr_curves.png", "测试集各类别 PR 曲线", "图 1　测试集 PR 曲线（IoU=0.5）")
        if history:
            figs += _fig(output_dir / "figures" / "training_history.png", "检测模型训练曲线", "图 2　训练 / 验证损失曲线")
        arch = str(vision.get("architecture", ""))
        arch_zh = ("两阶段：FCOS-Lite 前景定位 + CropClassifier 裁剪分类" if arch.startswith("two_stage")
                   else "FCOS-Lite 轻量检测网络") + "，纯 PyTorch 从零训练"
        if clf_history and clf_history.get("best_val_acc") is not None:
            arch_zh += f"（分类器验证准确率 {clf_history['best_val_acc']:.3f}）"
        sections.append(f"""
<section class="card">
  <div class="section-head"><div><div class="eyebrow">01 · VISION</div><h2>视觉检测模型</h2></div>
  <p class="section-note">{arch_zh}；工作点置信度阈值 {vision.get('conf_thresh')}，CPU 推理约 {vision.get('inference_fps_cpu')} FPS。</p></div>
  <div class="grid-2"><div>{figs}</div><div>{table}
  <p class="footnote">召回率同时作为工艺仿真中机器人对各类物料的抓取成功率输入。</p></div></div>
</section>""")

    # ------------------------------------------------------------------ 机器人演示
    if demo:
        sheet = _fig(output_dir / "demo" / "demo_sheet.jpg",
                     "智能机器人抓取演示拼图", "图 3　测试图像上的检测结果与抓取顺序（圆形编号 = 抓取先后，十字 = 抓取点）")
        pick_rows = []
        for item in demo["items"][:6]:
            s = item["schedule"]["summary"]
            picked = "、".join(f'{p["class_zh"]}→{p["bin"]}（{p["execute_at_s"]:.2f}s）' for p in item["schedule"]["picks"]) or "—"
            blocked = "；".join(f'{_zh_class(b["class"])}：{b["reason"]}' for b in item["schedule"]["blocked"]) or "—"
            pick_rows.append(
                "<tr>"
                f'<td class="name">{html.escape(Path(item["file_name"]).name)}</td>'
                f'<td class="num">{len(item["detections"])}</td>'
                f'<td class="num">{s["num_picks"]}</td>'
                f'<td>{html.escape(picked)}</td>'
                f'<td>{html.escape(blocked)}</td>'
                f'<td class="num">{s["num_residual"] + s["num_unpicked"]}</td>'
                "</tr>"
            )
        table = (
            '<div class="table-wrap"><table><thead><tr><th>图像</th><th class="num">检测</th><th class="num">抓取</th>'
            '<th>抓取动作（类别→料仓，执行时刻）</th><th>异常拦截</th><th class="num">残余/漏拣</th></tr></thead>'
            f'<tbody>{"".join(pick_rows)}</tbody></table></div>'
        )
        sections.append(f"""
<section class="card">
  <div class="section-head"><div><div class="eyebrow">02 · ROBOT SORTING</div><h2>智能分选机器人在线演示</h2></div>
  <p class="section-note">对 {demo.get('num_images')} 张测试图像执行 检测 → 抓取点估计 → 优先级调度，共生成 {demo.get('total_picks')} 个抓取动作、拦截 {demo.get('total_blocked')} 项异常。</p></div>
  {sheet}
  {table}
</section>""")

    # ------------------------------------------------------------------ 工艺仿真
    if plant:
        k = plant["kpis"]
        fig = _fig(output_dir / "figures" / "plant_outputs.png", "产品产量与组成", "图 4　各产品产量（左）与主要产品物料组成（右）")
        product_rows = []
        for key, p in plant["products"].items():
            product_rows.append(
                "<tr>"
                f'<td class="name">{html.escape(p["name"])}</td>'
                f'<td class="num">{_fmt(p["tph"], 3)}</td>'
                f'<td class="num">{_fmt(p["share_of_feed_pct"], 2)}%</td>'
                f'<td class="num">{_fmt(p["price_cny_per_t"], 0)}</td>'
                f'<td class="num">{_fmt(p["revenue_cny_per_h"], 1)}</td>'
                "</tr>"
            )
        product_table = (
            '<div class="table-wrap"><table><thead><tr><th>产品</th><th class="num">产量 (t/h)</th><th class="num">占入料</th>'
            '<th class="num">参考单价 (元/t)</th><th class="num">参考收入 (元/h)</th></tr></thead>'
            f'<tbody>{"".join(product_rows)}</tbody></table></div>'
        )

        kpi_rows = [
            ("再生骨料中砖砼占比", f'{_fmt(k["aggregate_brick_concrete_pct"], 2)}%'),
            ("再生骨料中可燃物杂质", f'{_fmt(k["aggregate_combustible_impurity_pct"], 2)}%'),
            ("再生骨料中石膏", f'{_fmt(k["aggregate_gypsum_pct"], 2)}%'),
            ("再生骨料中铁磁性金属", f'{_fmt(k["aggregate_ferrous_pct"], 2)}%'),
            ("铁磁性金属回收率", f'{_fmt(k["metal_recovery_pct"], 2)}%'),
            ("石膏从骨料线去除率", f'{_fmt(k["gypsum_removed_from_aggregate_pct"], 2)}%'),
            ("参考收入", f'{_fmt(k["revenue_cny_per_h"], 1)} 元/h（{_fmt(k["revenue_cny_per_t"], 1)} 元/t）'),
        ]
        kpi_html = "".join(f'<tr><td>{a}</td><td class="num">{b}</td></tr>' for a, b in kpi_rows)
        kpi_table = f'<div class="table-wrap"><table><thead><tr><th>关键指标</th><th class="num">数值</th></tr></thead><tbody>{kpi_html}</tbody></table></div>'

        rec_rows = []
        for m in PLANT_MATERIAL_ORDER:
            r = plant["recovery"].get(m)
            if not r:
                continue
            rec_rows.append(
                "<tr>"
                f'<td class="name">{_dot(m)}{PLANT_MATERIAL_ZH[m]}</td>'
                f'<td class="num">{_fmt(r["feed_tph"], 3)}</td>'
                f'<td class="num">{_fmt(r["to_product_tph"], 3)}</td>'
                f'<td class="num">{_fmt(r["rate_pct"], 1)}%</td>'
                f'<td>{html.escape(r.get("destination", ""))}</td>'
                "</tr>"
            )
        rec_table = (
            '<div class="table-wrap"><table><thead><tr><th>物料</th><th class="num">入料 (t/h)</th><th class="num">进入产品 (t/h)</th>'
            '<th class="num">回收/去除率</th><th>主要去向</th></tr></thead>'
            f'<tbody>{"".join(rec_rows)}</tbody></table></div>'
        )

        eq_rows = []
        eq_labels = {
            "primary_screen": "一级振动筛（450 mm）",
            "primary_crusher": "颚式粗碎机（>450 mm）",
            "secondary_screen": "二级振动筛（60 mm）",
            "magnet_1": "二级筛上磁选机",
            "air_separator": "风选机（60–250 mm 线）",
            "robot": "智能分选机器人（视觉 + 并联机械手）",
            "crusher_1": "骨料细碎机（风选重质物）",
            "crusher_2": "骨料细碎机（机器人残余料）",
        }
        for key, eq in plant["equipment"].items():
            if key == "robot":
                detail = (f'给料 {_fmt(eq["feed_tph"], 2)} t/h；目标件数/小时 '
                          + "、".join(f'{PLANT_MATERIAL_ZH[m]} {n}' for m, n in eq["target_items_per_hour"].items())
                          + f'；实际抓取 {eq["picks_total_per_hour"]} 件/h（产能利用率 {_fmt(eq["utilization_pct"], 1)}%）；'
                          + f'残余料 {_fmt(eq["residual_tph"], 2)} t/h')
            else:
                detail = _eq_detail(eq)
            eq_rows.append(f'<tr><td class="name">{eq_labels.get(key, html.escape(eq.get("name", key)))}</td><td>{html.escape(detail)}</td></tr>')
        eq_table = f'<div class="table-wrap"><table><thead><tr><th>设备</th><th>关键参数（t/h 除特别说明）</th></tr></thead><tbody>{"".join(eq_rows)}</tbody></table></div>'

        balance_badge = (
            f'<span class="badge ok">✓ 质量平衡闭合 · 误差 {plant["balance"]["error_pct"]:.6f}%</span>'
            if plant["balance"]["closed"] else
            f'<span class="badge warn">质量平衡误差 {plant["balance"]["error_pct"]:.4f}%</span>'
        )
        sections.append(f"""
<section class="card">
  <div class="section-head"><div><div class="eyebrow">03 · PROCESS SIMULATION</div><h2>多级筛分 + 机器人分选工艺仿真</h2></div>
  <p class="section-note">稳态质量流模型 · 入料 {_fmt(k["feed_tph"], 0)} t/h · {balance_badge}</p></div>
  {fig}
  <h3>产品产出</h3>
  {product_table}
  <div class="grid-2 top-gap">
    <div><h3>关键指标</h3>{kpi_table}</div>
    <div><h3>各物料去向</h3>{rec_table}</div>
  </div>
  <h3>设备负荷与物流</h3>
  {eq_table}
</section>""")

    # ------------------------------------------------------------------ 数据集
    if dataset:
        counts = dataset.get("counts", {})
        class_rows = []
        for c in dataset.get("classes", []):
            name = c["name"]
            class_rows.append(
                "<tr>"
                f'<td class="name">{_dot(name)}{html.escape(c["zh"])}</td>'
                f'<td class="num">{dataset.get("splits", {}).get("train", {}).get("classes", {}).get(name, 0)}</td>'
                f'<td class="num">{dataset.get("splits", {}).get("val", {}).get("classes", {}).get(name, 0)}</td>'
                f'<td class="num">{dataset.get("splits", {}).get("test", {}).get("classes", {}).get(name, 0)}</td>'
                "</tr>"
            )
        table = (
            '<div class="table-wrap"><table><thead><tr><th>类别</th><th class="num">训练集</th><th class="num">验证集</th><th class="num">测试集</th></tr></thead>'
            f'<tbody>{"".join(class_rows)}</tbody></table></div>'
        )
        preview = _fig(output_dir / "dataset_preview.jpg", "数据集样例与标注预览", "图 5　合成输送带数据集样例（框为真值标注）")
        sections.append(f"""
<section class="card">
  <div class="section-head"><div><div class="eyebrow">04 · DATASET</div><h2>图像数据集</h2></div>
  <p class="section-note">train {counts.get('train')} · val {counts.get('val')} · test {counts.get('test')} 张，{dataset.get('info', {}).get('image_size')}×{dataset.get('info', {}).get('image_size')} RGB，YOLO + COCO 风格双格式标注。</p></div>
  <div class="grid-2"><div>{preview}</div><div>{table}
  <p class="footnote">{html.escape(dataset.get('info', {}).get('note', ''))}</p></div></div>
</section>""")

    # ------------------------------------------------------------------ 组装 HTML
    sections_html = "\n".join(sections)
    generated_meta = f"生成时间 {generated_at}"
    if dataset:
        generated_meta += f" · 数据集 {dataset.get('info', {}).get('description', '')}"
    doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>建筑垃圾智能分选处理系统 · 运行看板</title>
<style>
:root {{
  color-scheme: light;
  --surface-0: #f6f7f9;
  --surface-1: #ffffff;
  --border: #e4e7ec;
  --text-primary: #191919;
  --text-secondary: #666666;
  --text-tertiary: #8a8a8a;
  --accent: #257de0;
  --ok-bg: #e7f6ea;
  --ok-text: #006c10;
  --warn-bg: #fff4d6;
  --warn-text: #7a5200;
  --radius: 14px;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0; background: var(--surface-0); color: var(--text-primary);
  font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans SC", -apple-system, "Segoe UI", sans-serif;
  line-height: 1.6; -webkit-font-smoothing: antialiased;
}}
.wrap {{ max-width: 1180px; margin: 0 auto; padding: 36px 24px 56px; }}
header.hero {{ padding: 12px 4px 26px; }}
.eyebrow {{ font-size: 12px; letter-spacing: .12em; color: var(--accent); font-weight: 700; }}
h1 {{ font-size: 34px; line-height: 1.25; margin: 8px 0 8px; font-weight: 700; }}
.lede {{ color: var(--text-secondary); font-size: 15px; margin: 0 0 10px; }}
.meta {{ color: var(--text-tertiary); font-size: 12.5px; }}
.tiles {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 22px; }}
.tile {{ background: var(--surface-1); border: 1px solid var(--border); border-radius: var(--radius); padding: 18px 18px 16px; }}
.tile-label {{ font-size: 12.5px; color: var(--text-secondary); }}
.tile-value {{ font-size: 30px; font-weight: 700; letter-spacing: -0.01em; margin: 4px 0 4px; line-height: 1.2; }}
.tile-value .unit {{ font-size: 14px; font-weight: 500; color: var(--text-secondary); }}
.tile-sub {{ font-size: 12px; color: var(--text-tertiary); }}
.card {{ background: var(--surface-1); border: 1px solid var(--border); border-radius: var(--radius); padding: 26px 26px 24px; margin-bottom: 22px; }}
.section-head {{ display: flex; justify-content: space-between; align-items: flex-end; gap: 24px; flex-wrap: wrap; margin-bottom: 16px; }}
.section-head h2 {{ font-size: 21px; margin: 4px 0 0; }}
.section-note {{ color: var(--text-secondary); font-size: 13px; max-width: 520px; margin: 0; }}
h3 {{ font-size: 14px; margin: 22px 0 8px; color: var(--text-primary); }}
.grid-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 22px; align-items: start; }}
.top-gap {{ margin-top: 4px; }}
@media (max-width: 860px) {{ .grid-2 {{ grid-template-columns: 1fr; }} }}
.figure {{ margin: 0 0 14px; }}
.figure img {{ width: 100%; height: auto; display: block; border: 1px solid var(--border); border-radius: 10px; background: #fff; }}
figcaption {{ font-size: 12px; color: var(--text-tertiary); margin-top: 6px; }}
.table-wrap {{ overflow-x: auto; }}
table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
th {{ text-align: left; font-weight: 600; color: var(--text-secondary); font-size: 12px; padding: 8px 10px; border-bottom: 1px solid var(--border); white-space: nowrap; }}
td {{ padding: 8px 10px; border-bottom: 1px solid #f0f1f3; vertical-align: top; }}
tr:last-child td {{ border-bottom: none; }}
td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; white-space: nowrap; }}
td.name {{ white-space: nowrap; font-weight: 600; }}
.dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 7px; vertical-align: 0; }}
.footnote {{ font-size: 12px; color: var(--text-tertiary); margin: 10px 0 0; }}
.badge {{ display: inline-block; font-size: 12px; font-weight: 600; padding: 3px 10px; border-radius: 999px; }}
.badge.ok {{ background: var(--ok-bg); color: var(--ok-text); }}
.badge.warn {{ background: var(--warn-bg); color: var(--warn-text); }}
footer {{ color: var(--text-tertiary); font-size: 12px; padding: 8px 4px 0; }}
footer code {{ background: #eceef1; color: #3a3f47; padding: 1px 5px; border-radius: 4px; }}
</style>
</head>
<body>
<div class="wrap">
  <header class="hero">
    <div class="eyebrow">BUILDING WASTE INTELLIGENT SORTING SYSTEM</div>
    <h1>建筑垃圾智能分选处理系统</h1>
    <p class="lede">多级筛分 · 机器视觉识别 · 智能机器人分选 · 质量流仿真</p>
    <div class="meta">{html.escape(generated_meta)}</div>
  </header>
  {sections_html}
  <footer>
    <p>复现：<code>python -m waste_sorting.cli all</code> · 本看板为静态自包含页面，所有数值来自实际运行输出（outputs/ 与 data/）。</p>
    <p>说明：图像数据集为程序化合成数据，用于演示与联调；价格与单件质量为工程估算，接入真实产线时请替换为真实标注数据与现场标定参数。</p>
  </footer>
</div>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(doc, encoding="utf-8")
    return out_html
