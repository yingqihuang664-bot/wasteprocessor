"""检测模型训练脚本/函数（CPU 可运行）。"""
from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..config import CLASS_NAMES
from ..data.dataset import DetectionDataset, collate_fn
from .loss import fcos_loss
from .model import FCOSLite, ModelConfig


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _batch_loss(
    model: FCOSLite,
    batch: dict[str, Any],
    weights: tuple[float, float, float] = (1.0, 2.0, 1.0),
    single_class: bool = False,
) -> dict[str, Any]:
    outputs = model(batch["images"])
    cls_w, reg_w, ctr_w = weights
    labels = batch["labels"]
    if single_class:
        # 两阶段模式：检测器只学习"前景/背景"，所有目标统一为类别 0
        labels = [torch.zeros_like(l) for l in labels]
    return fcos_loss(outputs, batch["boxes"], labels, reg_weight=reg_w, ctr_weight=ctr_w, cls_weight=cls_w)


def _evaluate_loss(
    model: FCOSLite,
    loader: DataLoader,
    weights: tuple[float, float, float] = (1.0, 2.0, 1.0),
    single_class: bool = False,
) -> dict[str, float]:
    model.eval()
    totals = {"loss": 0.0, "cls": 0.0, "reg": 0.0, "ctr": 0.0}
    n_batches = 0
    with torch.no_grad():
        for batch in loader:
            out = _batch_loss(model, batch, weights, single_class=single_class)
            for key in totals:
                totals[key] += float(out[key])
            n_batches += 1
    return {k: v / max(n_batches, 1) for k, v in totals.items()}


def train_model(
    data_dir: str | Path,
    output_path: str | Path,
    epochs: int = 30,
    batch_size: int = 8,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    input_size: int = 320,
    width: int = 24,
    fpn_channels: int = 48,
    seed: int = 42,
    max_train_images: int | None = None,
    max_val_images: int | None = None,
    log_every: int = 1,
    threads: int | None = None,
    resume: str | Path | None = None,
    cls_weight: float = 1.0,
    reg_weight: float = 2.0,
    ctr_weight: float = 1.0,
    single_class: bool = False,
) -> dict[str, Any]:
    """训练检测模型并把最佳权重保存到 output_path。返回训练历史。

    resume: 可选，从已有检查点加载权重继续训练（学习率重新按 lr 调度）。
    single_class: True 时只做单前景类定位（配合 classifier.CropClassifier 的两阶段方案）。
    """
    _seed_everything(seed)
    if threads:
        torch.set_num_threads(int(threads))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    train_ds = DetectionDataset(data_dir, "train", input_size=input_size, augment=True, seed=seed)
    val_ds = DetectionDataset(data_dir, "val", input_size=input_size, augment=False, seed=seed)
    if max_train_images and max_train_images < len(train_ds):
        train_ds.images = train_ds.images[:max_train_images]
    if max_val_images and max_val_images < len(val_ds):
        val_ds.images = val_ds.images[:max_val_images]

    drop_last = len(train_ds) >= batch_size and len(train_ds) % batch_size != 0
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=0,
        collate_fn=collate_fn, drop_last=drop_last, generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(
        val_ds, batch_size=min(batch_size, max(1, len(val_ds))), shuffle=False,
        num_workers=0, collate_fn=collate_fn,
    )

    if resume:
        prev = torch.load(Path(resume), map_location="cpu", weights_only=False)
        model_cfg = ModelConfig.from_dict(prev["model_config"])
        single_class = bool(prev.get("single_class", model_cfg.num_classes == 1))
    else:
        model_cfg = ModelConfig(num_classes=1 if single_class else len(CLASS_NAMES), width=width, fpn_channels=fpn_channels)
    model = FCOSLite(model_cfg)
    if resume:
        model.load_state_dict(prev["model_state"])
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps_per_epoch = max(1, math.ceil(len(train_loader)))
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = min(total_steps // 5, steps_per_epoch)  # 约 1 个 epoch 的线性预热

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    loss_weights = (float(cls_weight), float(reg_weight), float(ctr_weight))
    history: list[dict[str, Any]] = []
    best_val = float("inf")
    step = 0
    t_start = time.time()
    print(f"[train] 样本: train={len(train_ds)}, val={len(val_ds)} | 参数量: {n_params/1e6:.3f}M | "
          f"输入: {input_size}x{input_size} | epochs={epochs} batch={batch_size}")
    print(f"[train] 每个 epoch {len(train_loader)} 步，共 {total_steps} 步，设备 CPU")

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_start = time.time()
        sums = {"loss": 0.0, "cls": 0.0, "reg": 0.0, "ctr": 0.0, "num_pos": 0.0}
        n_batches = 0
        for batch in train_loader:
            out = _batch_loss(model, batch, loss_weights, single_class=single_class)
            optimizer.zero_grad(set_to_none=True)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()
            scheduler.step()
            step += 1
            for key in sums:
                value = out[key]
                sums[key] += float(value.detach()) if torch.is_tensor(value) else float(value)
            n_batches += 1

        train_metrics = {k: v / max(n_batches, 1) for k, v in sums.items()}
        val_metrics = _evaluate_loss(model, val_loader, loss_weights, single_class=single_class)
        entry = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train": train_metrics,
            "val": val_metrics,
            "seconds": round(time.time() - epoch_start, 2),
        }
        history.append(entry)

        improved = val_metrics["loss"] < best_val
        if improved:
            best_val = val_metrics["loss"]
            checkpoint = {
                "model_state": model.state_dict(),
                "model_config": model_cfg.to_dict(),
                "classes": list(CLASS_NAMES),
                "single_class": bool(single_class),
                "input_size": int(input_size),
                "epoch": epoch,
                "val_loss": float(best_val),
                "train_config": {
                    "data_dir": str(data_dir), "epochs": epochs, "batch_size": batch_size,
                    "lr": lr, "weight_decay": weight_decay, "seed": seed, "width": width,
                    "fpn_channels": fpn_channels, "max_train_images": max_train_images,
                },
                "history": history,
            }
            torch.save(checkpoint, output_path)

        if log_every and (epoch % log_every == 0 or epoch == 1 or epoch == epochs):
            print(
                f"  epoch {epoch:3d}/{epochs} | train loss {train_metrics['loss']:.4f} "
                f"(cls {train_metrics['cls']:.4f}, reg {train_metrics['reg']:.4f}, ctr {train_metrics['ctr']:.4f}, "
                f"pos {sums['num_pos']/max(n_batches,1):.1f}) | val loss {val_metrics['loss']:.4f} | "
                f"lr {entry['lr']:.2e} | {entry['seconds']:.1f}s{' *' if improved else ''}",
                flush=True,
            )

    history_path = output_path.with_name(output_path.stem + "_history.json")
    with history_path.open("w", encoding="utf-8") as f:
        json.dump({
            "params": n_params, "best_val_loss": best_val, "total_seconds": round(time.time() - t_start, 1),
            "epochs": history,
        }, f, ensure_ascii=False, indent=2)
    print(f"[train] 完成，用时 {time.time() - t_start:.1f}s，最佳 val loss={best_val:.4f}，权重：{output_path}")
    return {"best_val_loss": best_val, "history": history, "params": n_params, "checkpoint": str(output_path)}


def load_checkpoint(checkpoint_path: str | Path) -> tuple[FCOSLite, dict[str, Any]]:
    """加载检查点，返回 (eval 模式模型, 检查点字典)。"""
    ckpt = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    model = FCOSLite(ModelConfig.from_dict(ckpt["model_config"]))
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt


if __name__ == "__main__":  # 便于快速手动运行：python -m waste_sorting.vision.train
    from ..config import DEFAULT_DATA_DIR, DEFAULT_OUTPUT_DIR
    train_model(DEFAULT_DATA_DIR, DEFAULT_OUTPUT_DIR / "models" / "detector.pt")
