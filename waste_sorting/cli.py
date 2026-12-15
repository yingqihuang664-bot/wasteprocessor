"""命令行入口：python -m waste_sorting.cli <command> [options]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import DEFAULT_DATA_DIR, DEFAULT_OUTPUT_DIR, PlantConfig


def _print_json(data) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def cmd_generate_data(args: argparse.Namespace) -> None:
    from .data.synthetic import generate_dataset

    summary = generate_dataset(
        args.out, num_train=args.train, num_val=args.val, num_test=args.test,
        image_size=args.image_size, seed=args.seed, max_objects=args.max_objects,
        overwrite=args.overwrite,
    )
    print(f"数据集已生成：{args.out}")
    for split, info in summary["splits"].items():
        print(f"  {split}: {info['num_images']} 张图像 / {info['num_objects']} 个目标")
    print(f"  标注文件：{Path(args.out) / 'annotations'}（JSON）与 {Path(args.out) / 'labels'}（YOLO txt）")


def cmd_import_yolo(args: argparse.Namespace) -> None:
    from .data.yolo import import_yolo_split

    summary = import_yolo_split(args.images, args.labels, args.out, split=args.split)
    print(f"已导入 {summary['split']}：{summary['num_images']} 张图像 / {summary['num_objects']} 个目标 → {summary['out_dir']}")
    print("类别统计：" + "，".join(f"{k}={v}" for k, v in summary["classes"].items()))
    if summary["skipped_images_without_label"]:
        print(f"提示：{summary['skipped_images_without_label']} 张图像没有对应标注文件，已作为背景图保留。")
    print("下一步：python -m waste_sorting.cli train --data-dir " + str(args.out))


def cmd_train(args: argparse.Namespace) -> None:
    from .vision.train import train_model

    train_model(
        args.data_dir, args.output, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        weight_decay=args.weight_decay, input_size=args.input_size, width=args.width,
        fpn_channels=args.fpn_channels, seed=args.seed,
        max_train_images=args.max_train_images, max_val_images=args.max_val_images,
        resume=args.resume, cls_weight=args.cls_weight, reg_weight=args.reg_weight, ctr_weight=args.ctr_weight,
        single_class=args.single_class,
    )


def cmd_train_classifier(args: argparse.Namespace) -> None:
    from .vision.classifier import train_classifier

    train_classifier(
        args.data_dir, args.output, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        weight_decay=args.weight_decay, crop_size=args.crop_size, width=args.width,
        dropout=args.dropout, seed=args.seed,
    )


def cmd_evaluate(args: argparse.Namespace) -> None:
    from .plotting import plot_pr_curves
    from .vision.evaluate import evaluate_model, format_metrics_table

    metrics = evaluate_model(
        args.checkpoint, args.data_dir, split=args.split, conf_thresh=args.conf_thresh,
        iou_thresh=args.iou_thresh, nms_iou=args.nms_iou, batch_size=args.batch_size,
        output_json=args.output, max_images=args.max_images,
    )
    print(format_metrics_table(metrics))
    if args.output:
        pr_path = Path(args.output).parent.parent / "figures" / "pr_curves.png"
        plot_pr_curves(metrics, pr_path)
        print(f"指标：{args.output}")
        print(f"PR 曲线：{pr_path}")


def _load_plant_config(args: argparse.Namespace) -> PlantConfig:
    cfg = PlantConfig()
    if getattr(args, "config", None):
        with Path(args.config).open("r", encoding="utf-8") as f:
            cfg = PlantConfig.from_dict(json.load(f))
    if getattr(args, "feed_tph", None) is not None:
        cfg.feed_tph = float(args.feed_tph)
    if getattr(args, "robot_capacity", None) is not None:
        cfg.robot_capacity_picks_per_hour = float(args.robot_capacity)
    if getattr(args, "no_vision_recall", False):
        pass
    cfg.validate()
    return cfg


def cmd_simulate(args: argparse.Namespace) -> None:
    from .pipeline import simulate_and_report

    cfg = _load_plant_config(args)
    metrics_path = args.vision_metrics
    use_vision_recall = not args.no_vision_recall
    if metrics_path and metrics_path.lower() == "none":
        metrics_path = None
        use_vision_recall = False
    result = simulate_and_report(
        args.output_dir, args.data_dir, cfg=cfg, vision_metrics_path=metrics_path,
        use_vision_recall=use_vision_recall,
    )
    sim = result["sim"]
    print("工艺仿真完成：")
    _print_json(sim["kpis"])
    print(f"质量平衡：{sim['balance']}")
    print(f"报告：{result['report']}\n看板：{result['dashboard']}")


def cmd_demo(args: argparse.Namespace) -> None:
    from .demo import run_demo

    result = run_demo(
        args.checkpoint, args.data_dir, split=args.split, num_images=args.num_images,
        output_dir=args.output_dir, conf_thresh=args.conf_thresh,
        capacity_picks_per_hour=args.capacity, horizon_seconds=args.horizon,
    )
    print(f"演示完成：{result['num_images']} 张图像，检测 {result['total_detections']} 个目标，"
          f"抓取 {result['total_picks']} 件，异常拦截 {result['total_blocked']} 项")
    for item in result["items"]:
        picks = "、".join(f"#{p['pick_id']}{p['class_zh']}→{p['bin']}" for p in item["schedule"]["picks"]) or "—"
        print(f"  {Path(item['file_name']).name}: 检测 {len(item['detections'])}，抓取：{picks}，"
              f"异常 {len(item['schedule']['blocked'])}，残余 {len(item['schedule']['residual'])}")
    print(f"标注图：{args.output_dir}\n拼图：{result.get('sheet_path')}")


def cmd_dashboard(args: argparse.Namespace) -> None:
    from .pipeline import make_dataset_preview
    from .web.dashboard import build_dashboard

    preview = Path(args.output_dir) / "dataset_preview.jpg"
    if not preview.exists() and (Path(args.data_dir) / "dataset.json").exists():
        make_dataset_preview(args.data_dir, preview)
    path = build_dashboard(args.output_dir, args.data_dir, args.output)
    print(f"看板已生成：{path}")


def cmd_all(args: argparse.Namespace) -> None:
    from .pipeline import run_all

    result = run_all(
        data_dir=args.data_dir, output_dir=args.output_dir,
        num_train=args.train, num_val=args.val, num_test=args.test, image_size=args.image_size,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, input_size=args.input_size,
        seed=args.seed, regenerate_data=args.regenerate_data, retrain=args.retrain,
        conf_thresh=args.conf_thresh, feed_tph=args.feed_tph, demo_images=args.demo_images,
        classifier_epochs=args.classifier_epochs, classifier_crop_size=args.classifier_crop_size,
    )
    print("\n全部完成。")
    print(f"看板：{result['dashboard']}\n报告：{result['report']}")
    _print_json(result["timings"])


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    from .web.app import create_app

    app = create_app(checkpoint=args.checkpoint, data_dir=args.data_dir, output_dir=args.output_dir)
    print(f"启动服务：http://{args.host}:{args.port}/  （看板）  http://{args.host}:{args.port}/predict  （图像上传检测）")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m waste_sorting.cli",
        description="建筑垃圾智能分选处理系统：多级筛分 + 智能机器人分选（视觉检测 + 工艺仿真）",
    )
    sub = p.add_subparsers(dest="command", required=True)

    d = DEFAULT_DATA_DIR
    o = DEFAULT_OUTPUT_DIR

    g = sub.add_parser("generate-data", help="生成合成建筑垃圾图像数据集")
    g.add_argument("--out", default=str(d))
    g.add_argument("--train", type=int, default=400)
    g.add_argument("--val", type=int, default=80)
    g.add_argument("--test", type=int, default=80)
    g.add_argument("--image-size", type=int, default=448)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--max-objects", type=int, default=11)
    g.add_argument("--overwrite", action="store_true")
    g.set_defaults(func=cmd_generate_data)

    iy = sub.add_parser("import-yolo", help="导入 YOLO 格式的真实标注数据（每个 split 调用一次）")
    iy.add_argument("--images", required=True, help="图像目录")
    iy.add_argument("--labels", required=True, help="YOLO txt 标注目录")
    iy.add_argument("--split", default="train", choices=["train", "val", "test"])
    iy.add_argument("--out", default=str(d))
    iy.set_defaults(func=cmd_import_yolo)

    t = sub.add_parser("train", help="训练 FCOS-Lite 定位/检测模型（--single-class 为两阶段方案第一阶段）")
    t.add_argument("--data-dir", default=str(d))
    t.add_argument("--output", default=str(o / "models" / "detector.pt"))
    t.add_argument("--epochs", type=int, default=12)
    t.add_argument("--batch-size", type=int, default=8)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--weight-decay", type=float, default=1e-4)
    t.add_argument("--input-size", type=int, default=320)
    t.add_argument("--width", type=int, default=24)
    t.add_argument("--fpn-channels", type=int, default=48)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--max-train-images", type=int, default=None)
    t.add_argument("--max-val-images", type=int, default=None)
    t.add_argument("--resume", default=None, help="从已有检查点继续训练（可选）")
    t.add_argument("--cls-weight", type=float, default=1.0)
    t.add_argument("--reg-weight", type=float, default=2.0)
    t.add_argument("--ctr-weight", type=float, default=1.0)
    t.add_argument("--single-class", action="store_true", help="单前景类定位模式（两阶段方案第一阶段）")
    t.set_defaults(func=cmd_train)

    tc = sub.add_parser("train-classifier", help="训练两阶段方案的裁剪分类器（CropClassifier）")
    tc.add_argument("--data-dir", default=str(d))
    tc.add_argument("--output", default=str(o / "models" / "classifier.pt"))
    tc.add_argument("--epochs", type=int, default=12)
    tc.add_argument("--batch-size", type=int, default=64)
    tc.add_argument("--lr", type=float, default=2e-3)
    tc.add_argument("--weight-decay", type=float, default=1e-4)
    tc.add_argument("--crop-size", type=int, default=64)
    tc.add_argument("--width", type=int, default=24)
    tc.add_argument("--dropout", type=float, default=0.15)
    tc.add_argument("--seed", type=int, default=42)
    tc.set_defaults(func=cmd_train_classifier)

    e = sub.add_parser("evaluate", help="在测试集上评估检测模型")
    e.add_argument("--checkpoint", default=str(o / "models" / "detector.pt"))
    e.add_argument("--data-dir", default=str(d))
    e.add_argument("--split", default="test")
    e.add_argument("--conf-thresh", type=float, default=0.35)
    e.add_argument("--iou-thresh", type=float, default=0.5)
    e.add_argument("--nms-iou", type=float, default=0.45)
    e.add_argument("--batch-size", type=int, default=8)
    e.add_argument("--output", default=str(o / "metrics" / "vision_test.json"))
    e.add_argument("--max-images", type=int, default=None)
    e.set_defaults(func=cmd_evaluate)

    s = sub.add_parser("simulate", help="运行多级筛分 + 机器人分选工艺仿真")
    s.add_argument("--config", default=None, help="PlantConfig JSON 文件（可选）")
    s.add_argument("--data-dir", default=str(d))
    s.add_argument("--output-dir", default=str(o))
    s.add_argument("--vision-metrics", default=None, help="视觉评估 JSON；传 none 则使用配置默认召回率")
    s.add_argument("--feed-tph", type=float, default=None)
    s.add_argument("--robot-capacity", type=float, default=None, help="机器人抓取节拍上限（件/小时）")
    s.add_argument("--no-vision-recall", action="store_true")
    s.set_defaults(func=cmd_simulate)

    dm = sub.add_parser("demo", help="在测试图像上演示检测 + 抓取点 + 机器人调度")
    dm.add_argument("--checkpoint", default=str(o / "models" / "detector.pt"))
    dm.add_argument("--data-dir", default=str(d))
    dm.add_argument("--split", default="test")
    dm.add_argument("--num-images", type=int, default=6)
    dm.add_argument("--conf-thresh", type=float, default=0.35)
    dm.add_argument("--capacity", type=float, default=2400.0)
    dm.add_argument("--horizon", type=float, default=8.0)
    dm.add_argument("--output-dir", default=str(o / "demo"))
    dm.set_defaults(func=cmd_demo)

    db = sub.add_parser("dashboard", help="生成自包含 HTML 看板")
    db.add_argument("--data-dir", default=str(d))
    db.add_argument("--output-dir", default=str(o))
    db.add_argument("--output", default=None)
    db.set_defaults(func=cmd_dashboard)

    a = sub.add_parser("all", help="一键运行：生成数据 → 训练 → 评估 → 演示 → 仿真 → 看板")
    a.add_argument("--data-dir", default=str(d))
    a.add_argument("--output-dir", default=str(o))
    a.add_argument("--train", type=int, default=400)
    a.add_argument("--val", type=int, default=80)
    a.add_argument("--test", type=int, default=80)
    a.add_argument("--image-size", type=int, default=448)
    a.add_argument("--epochs", type=int, default=12)
    a.add_argument("--batch-size", type=int, default=8)
    a.add_argument("--lr", type=float, default=2e-3)
    a.add_argument("--input-size", type=int, default=320)
    a.add_argument("--seed", type=int, default=42)
    a.add_argument("--regenerate-data", action="store_true")
    a.add_argument("--retrain", action="store_true")
    a.add_argument("--conf-thresh", type=float, default=0.35)
    a.add_argument("--feed-tph", type=float, default=50.0)
    a.add_argument("--demo-images", type=int, default=6)
    a.add_argument("--classifier-epochs", type=int, default=12)
    a.add_argument("--classifier-crop-size", type=int, default=64)
    a.set_defaults(func=cmd_all)

    sv = sub.add_parser("serve", help="启动 FastAPI 服务（看板 + 图像上传检测）")
    sv.add_argument("--checkpoint", default=str(o / "models" / "detector.pt"))
    sv.add_argument("--data-dir", default=str(d))
    sv.add_argument("--output-dir", default=str(o))
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.set_defaults(func=cmd_serve)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
