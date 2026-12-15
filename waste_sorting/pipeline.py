"""一键流水线：数据生成 → 模型训练 → 评估 → 工艺仿真 → 在线演示 → 看板。"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch

from PIL import Image

from .config import (
    CLASS_NAMES, DEFAULT_DATA_DIR, DEFAULT_OUTPUT_DIR, PlantConfig, with_robot_recall,
)
from .data.dataset import load_annotation_index
from .data.synthetic import generate_dataset
from .demo import run_demo
from .plotting import plot_plant_outputs, plot_pr_curves, plot_training_history
from .process.plant import run_plant_simulation
from .reporting import build_markdown_report, write_markdown_report
from .vision.classifier import train_classifier
from .vision.evaluate import evaluate_model, format_metrics_table, robot_recall_from_metrics
from .vision.train import train_model
from .vision.visualize import draw_ground_truth
from .web.dashboard import build_dashboard


def make_dataset_preview(data_dir: str | Path, out_path: str | Path, split: str = "train", n: int = 8) -> Path:
    """生成带真值框的数据集样例网格图。"""
    data_dir = Path(data_dir)
    images_index, anns_index = load_annotation_index(data_dir, split)

    def annotate(img: Image.Image, image_info: dict[str, Any]) -> Image.Image:
        return draw_ground_truth(img, anns_index.get(image_info["id"], []), CLASS_NAMES)

    ids = list(images_index.keys())
    if n < len(ids):
        step = max(1, len(ids) // n)
        ids = ids[::step][:n]
    # 直接读取并标注，复用 make_preview_grid 的拼图能力
    from PIL import ImageOps

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = 4 if len(ids) >= 4 else len(ids)
    cols = max(1, cols)
    rows = (len(ids) + cols - 1) // cols
    tile = 320
    grid = Image.new("RGB", (cols * tile, rows * tile), (24, 24, 24))
    for i, img_id in enumerate(ids):
        info = images_index[img_id]
        img = Image.open(data_dir / info["file_name"]).convert("RGB")
        img = annotate(img, info)
        img = ImageOps.fit(img, (tile, tile), method=Image.LANCZOS)
        grid.paste(img, ((i % cols) * tile, (i // cols) * tile))
    grid.save(out, quality=93)
    return out


def simulate_and_report(
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    data_dir: str | Path = DEFAULT_DATA_DIR,
    cfg: PlantConfig | None = None,
    vision_metrics_path: str | Path | None = None,
    demo_result: dict[str, Any] | None = None,
    use_vision_recall: bool = True,
) -> dict[str, Any]:
    """运行工艺仿真，写出 JSON、图表、Markdown 报告与看板。"""
    output_dir = Path(output_dir)
    data_dir = Path(data_dir)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)
    cfg = cfg or PlantConfig()
    cfg.validate()

    metrics = None
    metrics_path = Path(vision_metrics_path) if vision_metrics_path else output_dir / "metrics" / "vision_test.json"
    if use_vision_recall and metrics_path.exists():
        with metrics_path.open("r", encoding="utf-8") as f:
            metrics = json.load(f)
        cfg = with_robot_recall(cfg, robot_recall_from_metrics(metrics))

    sim = run_plant_simulation(cfg)
    sim["inputs"] = {
        "vision_metrics": str(metrics_path) if metrics else None,
        "robot_recall_source": "vision_metrics" if metrics else "config_default",
    }
    with (output_dir / "plant_report.json").open("w", encoding="utf-8") as f:
        json.dump(sim, f, ensure_ascii=False, indent=2)

    figures: dict[str, str] = {}
    figures["plant_outputs"] = str(plot_plant_outputs(sim, output_dir / "figures" / "plant_outputs.png", feed_tph=cfg.feed_tph))
    if metrics:
        figures["pr_curves"] = str(plot_pr_curves(metrics, output_dir / "figures" / "pr_curves.png"))
    history_path = output_dir / "models" / "detector_history.json"
    if history_path.exists():
        figures["training_history"] = str(plot_training_history(history_path, output_dir / "figures" / "training_history.png"))

    dataset_meta = None
    if (data_dir / "dataset.json").exists():
        with (data_dir / "dataset.json").open("r", encoding="utf-8") as f:
            dataset_meta = json.load(f)
        preview_path = output_dir / "dataset_preview.jpg"
        if not preview_path.exists():
            make_dataset_preview(data_dir, preview_path)

    # 演示结果：若未显式传入但输出目录已有则读取
    if demo_result is None and (output_dir / "demo" / "demo_result.json").exists():
        with (output_dir / "demo" / "demo_result.json").open("r", encoding="utf-8") as f:
            demo_result = json.load(f)

    report = build_markdown_report(sim, metrics, dataset_meta, demo_result)
    write_markdown_report(report, output_dir / "report.md")

    dashboard = build_dashboard(output_dir, data_dir)
    return {"sim": sim, "metrics": metrics, "figures": figures, "report": str(output_dir / "report.md"),
            "dashboard": str(dashboard)}


def run_all(
    data_dir: str | Path = DEFAULT_DATA_DIR,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    num_train: int = 400,
    num_val: int = 80,
    num_test: int = 80,
    image_size: int = 448,
    epochs: int = 12,
    batch_size: int = 8,
    lr: float = 2e-3,
    input_size: int = 320,
    seed: int = 42,
    regenerate_data: bool = False,
    retrain: bool = False,
    conf_thresh: float = 0.35,
    feed_tph: float = 50.0,
    demo_images: int = 6,
    classifier_epochs: int = 12,
    classifier_crop_size: int = 64,
) -> dict[str, Any]:
    """执行完整流水线（两阶段：单前景类 FCOS-Lite 定位 + CNN 裁剪分类）。

    默认在已有数据和权重时跳过生成/训练以节省时间。
    """
    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    timings: dict[str, float] = {}

    # 1. 数据集
    if regenerate_data or not (data_dir / "dataset.json").exists():
        t = time.time()
        generate_dataset(data_dir, num_train=num_train, num_val=num_val, num_test=num_test,
                         image_size=image_size, seed=seed, overwrite=True)
        timings["generate_data_s"] = round(time.time() - t, 2)
        print(f"[1/6] 数据集已生成：{data_dir}（{timings['generate_data_s']}s）")
    else:
        print(f"[1/6] 使用已有数据集：{data_dir}")

    preview = output_dir / "dataset_preview.jpg"
    make_dataset_preview(data_dir, preview)

    # 2. 训练：定位器（单前景类）+ 裁剪分类器
    checkpoint = output_dir / "models" / "detector.pt"
    classifier_path = output_dir / "models" / "classifier.pt"
    need_detector = retrain or not checkpoint.exists()
    if not need_detector:
        try:
            meta = torch.load(checkpoint, map_location="cpu", weights_only=False)
            need_detector = not bool(meta.get("single_class", meta.get("model_config", {}).get("num_classes") == 1))
        except Exception:
            need_detector = True
    if need_detector:
        t = time.time()
        train_model(data_dir, checkpoint, epochs=epochs, batch_size=batch_size, lr=lr,
                    input_size=input_size, seed=seed, single_class=True)
        timings["train_detector_s"] = round(time.time() - t, 2)
        print(f"[2/6] 定位器训练完成：{checkpoint}（{timings['train_detector_s']}s）")
    else:
        print(f"[2/6] 使用已有定位器权重：{checkpoint}")

    if retrain or need_detector or not classifier_path.exists():
        t = time.time()
        train_classifier(data_dir, classifier_path, epochs=classifier_epochs,
                         crop_size=classifier_crop_size, seed=seed)
        timings["train_classifier_s"] = round(time.time() - t, 2)
        print(f"[2/6] 分类器训练完成：{classifier_path}（{timings['train_classifier_s']}s）")
    else:
        print(f"[2/6] 使用已有分类器权重：{classifier_path}")

    # 3. 评估
    t = time.time()
    metrics_path = output_dir / "metrics" / "vision_test.json"
    metrics = evaluate_model(checkpoint, data_dir, split="test", conf_thresh=conf_thresh, output_json=metrics_path)
    plot_pr_curves(metrics, output_dir / "figures" / "pr_curves.png")
    timings["evaluate_s"] = round(time.time() - t, 2)
    print(f"[3/6] 评估完成（{timings['evaluate_s']}s）\n{format_metrics_table(metrics)}\n")

    # 4. 在线演示
    t = time.time()
    demo = run_demo(checkpoint, data_dir, split="test", num_images=demo_images,
                    output_dir=output_dir / "demo", conf_thresh=conf_thresh)
    timings["demo_s"] = round(time.time() - t, 2)
    print(f"[4/6] 在线演示完成：抓取 {demo['total_picks']} 件，异常 {demo['total_blocked']} 项（{timings['demo_s']}s）")

    # 5. 工艺仿真 + 报告
    t = time.time()
    cfg = PlantConfig(feed_tph=feed_tph)
    result = simulate_and_report(output_dir, data_dir, cfg=cfg, vision_metrics_path=metrics_path, demo_result=demo)
    timings["simulate_s"] = round(time.time() - t, 2)
    print(f"[5/6] 工艺仿真完成：再生骨料 {result['sim']['kpis']['aggregate_tph']} t/h，"
          f"质量平衡闭合={result['sim']['balance']['closed']}（{timings['simulate_s']}s）")

    # 6. 看板
    print(f"[6/6] 看板：{result['dashboard']} | 报告：{result['report']}")
    timings["total_s"] = round(time.time() - t0, 2)
    with (output_dir / "pipeline_summary.json").open("w", encoding="utf-8") as f:
        json.dump({"timings": timings, "checkpoint": str(checkpoint), "dashboard": result["dashboard"],
                   "report": result["report"]}, f, ensure_ascii=False, indent=2)
    return {"metrics": metrics, "demo": demo, "sim": result["sim"], "dashboard": result["dashboard"],
            "report": result["report"], "timings": timings}
