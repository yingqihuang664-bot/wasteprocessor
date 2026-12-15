"""推理产物打包加载：检测器 +（两阶段模式下的）裁剪分类器。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .classifier import CropClassifier, load_classifier
from .train import load_checkpoint


def load_inference_bundle(checkpoint_path: str | Path) -> tuple[Any, dict[str, Any], CropClassifier | None]:
    """加载检查点；若是单前景类检测器，则自动加载同目录下的 classifier.pt。

    返回 (detector, checkpoint_dict, classifier_or_None)。
    """
    checkpoint_path = Path(checkpoint_path)
    model, ckpt = load_checkpoint(checkpoint_path)
    classifier = None
    is_single_class = bool(ckpt.get("single_class")) or int(ckpt.get("model_config", {}).get("num_classes", 0)) == 1
    if is_single_class:
        clf_path = checkpoint_path.with_name(ckpt.get("classifier_file", "classifier.pt"))
        if clf_path.exists():
            classifier, _ = load_classifier(clf_path)
    return model, ckpt, classifier
