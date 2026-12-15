"""把视觉评估与工艺仿真结果汇总为 Markdown 报告。"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

from .config import MATERIALS


def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def build_markdown_report(
    sim: dict[str, Any],
    vision_metrics: dict[str, Any] | None = None,
    dataset_meta: dict[str, Any] | None = None,
    demo_result: dict[str, Any] | None = None,
    generated_at: str | None = None,
) -> str:
    generated_at = generated_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    kpis = sim["kpis"]
    parts: list[str] = []
    parts.append("# 建筑垃圾智能分选处理系统 —— 运行报告\n")
    parts.append(f"生成时间：{generated_at}\n")

    parts.append("## 1. 核心结论\n")
    parts.append(
        f"- 视觉检测模型在测试集上 **mAP@0.5 = {_fmt(vision_metrics.get('map50') if vision_metrics else None, 4)}**，"
        f"工作点 Precision = {_fmt(vision_metrics.get('precision') if vision_metrics else None, 4)}、"
        f"Recall = {_fmt(vision_metrics.get('recall') if vision_metrics else None, 4)}。\n"
        if vision_metrics else "- 未提供视觉评估结果，机器人召回率使用默认配置值。\n"
    )
    parts.append(
        f"- {kpis['feed_tph']:.0f} t/h 入料经多级筛分 + 智能机器人分选后，产出再生骨料 "
        f"**{kpis['aggregate_tph']:.2f} t/h**（占入料 {kpis['aggregate_share_pct']:.1f}%），"
        f"风选轻质物 {kpis['light_fraction_tph']:.2f} t/h（可燃物纯度 {kpis['rdf_combustible_purity_pct']:.1f}%）。\n"
    )
    parts.append(
        f"- 智能分选机器人抓取 {kpis['robot_picks_per_hour']} 件/h，产能利用率 "
        f"{kpis['robot_capacity_utilization_pct']:.1f}%，从骨料线中去除 {kpis['gypsum_removed_from_aggregate_pct']:.1f}% 的石膏。\n"
    )
    parts.append(f"- 质量平衡闭合：入料 {sim['balance']['feed_tph']:.4f} t/h，产品合计 {sim['balance']['products_tph']:.4f} t/h，"
                 f"误差 {sim['balance']['error_pct']:.6f}%。\n")

    if vision_metrics:
        parts.append("\n## 2. 视觉识别评估\n")
        arch = str(vision_metrics.get("architecture", ""))
        arch_zh = ("两阶段（FCOS-Lite 前景定位 + CropClassifier 裁剪分类）" if arch.startswith("two_stage")
                   else "FCOS-Lite 多类别检测")
        parts.append(
            f"模型：{arch_zh}（定位输入 {vision_metrics['input_size']}×{vision_metrics['input_size']}，CPU 从零训练）；"
            f"评估集：{vision_metrics['split']}，{vision_metrics['num_images']} 张图像 / {vision_metrics['num_gt']} 个目标；"
            f"工作点置信度阈值 {vision_metrics['conf_thresh']}，IoU 阈值 {vision_metrics['iou_thresh']}；"
            f"CPU 推理约 {vision_metrics['inference_fps_cpu']} FPS。\n"
        )
        rows = []
        for name, info in vision_metrics["per_class"].items():
            rows.append([
                MATERIALS[name].zh, _fmt(info["ap50"], 4), _fmt(info["precision"], 4),
                _fmt(info["recall"], 4), _fmt(info["f1"], 4), info["support"],
            ])
        parts.append(_md_table(["类别", "AP@0.5", "Precision", "Recall", "F1", "标注数"], rows))
        parts.append("")

    parts.append("\n## 3. 工艺仿真结果\n")
    if dataset_meta:
        counts = dataset_meta.get("counts", {})
        parts.append(
            f"图像数据集：train {counts.get('train', '-')} / val {counts.get('val', '-')} / test {counts.get('test', '-')} 张；"
            f"{dataset_meta.get('info', {}).get('note', '')}\n"
        )
    product_rows = []
    for key, p in sim["products"].items():
        product_rows.append([
            p["name"], f"{p['tph']:.3f}", f"{p['share_of_feed_pct']:.2f}%",
            f"{p['price_cny_per_t']:.0f}", f"{p['revenue_cny_per_h']:.1f}",
        ])
    parts.append(_md_table(["产品", "产量 (t/h)", "占入料", "参考单价 (元/t)", "参考收入 (元/h)"], product_rows))
    parts.append("")

    kpi_rows = [
        ["再生骨料中砖砼占比", f"{kpis['aggregate_brick_concrete_pct']:.2f}%"],
        ["再生骨料中可燃物杂质", f"{kpis['aggregate_combustible_impurity_pct']:.2f}%"],
        ["再生骨料中石膏", f"{kpis['aggregate_gypsum_pct']:.2f}%"],
        ["再生骨料中铁磁性金属", f"{kpis['aggregate_ferrous_pct']:.2f}%"],
        ["风选轻质物可燃物纯度", f"{kpis['rdf_combustible_purity_pct']:.2f}%"],
        ["风选轻质物惰性杂质", f"{kpis['rdf_inert_impurity_pct']:.2f}%"],
        ["铁磁性金属回收率", f"{kpis['metal_recovery_pct']:.2f}%"],
        ["石膏从骨料线去除率", f"{kpis['gypsum_removed_from_aggregate_pct']:.2f}%"],
        ["机器人抓取节拍", f"{kpis['robot_picks_per_hour']} 件/h（利用率 {kpis['robot_capacity_utilization_pct']:.1f}%）"],
        ["机器人抓取物料量", f"{kpis['robot_picked_mass_tph']:.3f} t/h"],
        ["参考收入", f"{kpis['revenue_cny_per_h']:.1f} 元/h（{kpis['revenue_cny_per_t']:.1f} 元/t）"],
    ]
    parts.append(_md_table(["指标", "数值"], kpi_rows))
    parts.append("")

    parts.append("\n### 设备负荷\n")
    equip_rows = []
    for key, eq in sim["equipment"].items():
        detail = []
        for k, v in eq.items():
            if k in ("name",):
                continue
            if isinstance(v, float):
                detail.append(f"{k}={v:.3f}")
            elif isinstance(v, dict):
                detail.append(f"{k}=" + ",".join(f"{kk}:{vv}" for kk, vv in v.items()))
            else:
                detail.append(f"{k}={v}")
        equip_rows.append([eq["name"], "；".join(detail)])
    parts.append(_md_table(["设备", "关键参数"], equip_rows))
    parts.append("")

    parts.append("\n### 各物料去向回收率\n")
    rec_rows = []
    for m, r in sim["recovery"].items():
        rec_rows.append([MATERIALS[m].zh, f"{r['feed_tph']:.3f}", f"{r['to_product_tph']:.3f}", f"{r['rate_pct']:.2f}%", r.get("destination", "")])
    parts.append(_md_table(["物料", "入料 (t/h)", "进入产品 (t/h)", "回收/去除率", "主要去向"], rec_rows))
    parts.append("")

    parts.append("\n## 4. 机器人在线演示\n")
    if demo_result:
        parts.append(
            f"在 {demo_result['num_images']} 张 {demo_result['split']} 图像上共检测到 {demo_result['total_detections']} 个目标，"
            f"生成抓取动作 {demo_result['total_picks']} 个，异常拦截 {demo_result['total_blocked']} 项。"
            f"标注示例见 `{demo_result.get('sheet_path', '')}`。\n"
        )
        rows = []
        for it in demo_result["items"]:
            s = it["schedule"]["summary"]
            classes = "、".join(p["class_zh"] for p in it["schedule"]["picks"]) or "—"
            rows.append([Path(it["file_name"]).name, len(it["detections"]), s["num_picks"], classes, s["num_blocked"], s["num_residual"]])
        parts.append(_md_table(["图像", "检测数", "抓取数", "抓取类别", "异常拦截", "残余料"], rows))
        parts.append("")
    else:
        parts.append("未运行在线演示。\n")

    parts.append("\n## 5. 模型与假设说明\n")
    parts.append(
        "- 图像数据集为程序化渲染的合成数据集（5 类物料、带 YOLO/COCO 风格标注），用于打通训练—评估—仿真链路；"
        "接入真实产线时应替换为真实标注图像并重新训练。\n"
        "- 检测网络为纯 PyTorch 实现的轻量 FCOS，不依赖预训练权重；抓取点由前景掩膜距离变换估计。\n"
        "- 工艺仿真为稳态质量流模型：筛分按各物料粒径分布精确分流；磁选、风选、机器人抓取与破碎损失按配置效率计算；"
        "机器人召回率取自视觉模型在测试集工作点下的分类别召回率。\n"
        "- 价格、密度、单件质量等为演示用工程估算值，实际项目需以现场标定与合同价格替换。\n"
    )
    return "\n".join(parts)


def _fmt(value: Any, nd: int = 4) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{nd}f}"
    except (TypeError, ValueError):
        return str(value)


def write_markdown_report(text: str, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p
