"""Reusable classifier inference and comparison-status helpers for DefectGen Studio.

Designed so notebooks and the future website (`app/`) share the exact ResNet18
architecture and aspect-ratio-preserving preprocessing from Phase 2 (Model A)
without duplicating model logic.

This module never fabricates Model B checkpoints or metrics. When Model B has
not been trained, availability flags explicitly return ``False``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from config.paths import (
    AUGMENTED_CHECKPOINT_PATH,
    BASELINE_CHECKPOINT_PATH,
    BASELINE_RESULTS_DIR,
    FINAL_RESULTS_DIR,
    MODEL_B_RESULTS_DIR,
    SYNTHETIC_METADATA_DIR,
)

DEFAULT_IMAGE_SIZE = 224
DEFAULT_IMAGENET_MEAN = (0.485, 0.456, 0.406)
DEFAULT_IMAGENET_STD = (0.229, 0.224, 0.225)
DEFAULT_CLASS_NAMES = ["Defect-free", "Defective"]


class ResizeWithPadding:
    """Resize RGB image to fit ``size x size`` preserving aspect ratio on a black canvas.

    Matches the exact deterministic preprocessing used to train and evaluate Model A
    in ``notebooks/02_baseline_classifier.ipynb``.
    """

    def __init__(self, size: int = DEFAULT_IMAGE_SIZE, fill: tuple[int, int, int] = (0, 0, 0)):
        self.size = int(size)
        self.fill = fill

    def __call__(self, image: Image.Image) -> Image.Image:
        img = image.convert("RGB").copy()
        img.thumbnail((self.size, self.size), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (self.size, self.size), self.fill)
        left = (self.size - img.width) // 2
        top = (self.size - img.height) // 2
        canvas.paste(img, (left, top))
        return canvas


def build_classifier_transform(
    image_size: int = DEFAULT_IMAGE_SIZE,
    mean: tuple[float, float, float] = DEFAULT_IMAGENET_MEAN,
    std: tuple[float, float, float] = DEFAULT_IMAGENET_STD,
) -> transforms.Compose:
    """Return the exact deterministic transform used for Model A inference."""
    return transforms.Compose([
        ResizeWithPadding(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])


def load_classifier_checkpoint(
    checkpoint_path: str | Path = BASELINE_CHECKPOINT_PATH,
    device: str | torch.device | None = None,
) -> tuple[nn.Module, dict[str, Any], transforms.Compose, torch.device]:
    """Load a saved DefectGen Studio ResNet18 binary classifier checkpoint.

    Returns ``(model, metadata, transform, resolved_device)``.
    Raises ``FileNotFoundError`` with clear instructions if the external checkpoint
    binary is not placed at ``checkpoint_path``.
    """
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(
            f"Classifier checkpoint not found at '{ckpt_path}'. "
            "Model checkpoints (.pth) are stored outside GitHub; place "
            "baseline_resnet18.pth into models/baseline/ or configure DEFECTGEN_PROJECT_ROOT."
        )

    resolved_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    checkpoint = torch.load(ckpt_path, map_location=resolved_device, weights_only=False)
    arch = checkpoint.get("architecture", "resnet18")
    num_classes = int(checkpoint.get("num_classes", 2))
    if arch != "resnet18" or num_classes != 2:
        raise ValueError(f"Unsupported checkpoint architecture={arch!r}, num_classes={num_classes}.")

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model = model.to(resolved_device)
    model.eval()

    image_size = int(checkpoint.get("image_size", DEFAULT_IMAGE_SIZE))
    mean = tuple(checkpoint.get("imagenet_mean", DEFAULT_IMAGENET_MEAN))
    std = tuple(checkpoint.get("imagenet_std", DEFAULT_IMAGENET_STD))
    transform = build_classifier_transform(image_size=image_size, mean=mean, std=std)

    metadata = {k: v for k, v in checkpoint.items() if k != "model_state_dict"}
    metadata.setdefault("class_names", DEFAULT_CLASS_NAMES)
    return model, metadata, transform, resolved_device


def predict_single_image(
    model: nn.Module,
    image_or_path: str | Path | Image.Image,
    *,
    transform: transforms.Compose | None = None,
    device: torch.device | str | None = None,
    class_names: list[str] | None = None,
) -> dict[str, Any]:
    """Run binary defect prediction on a single PIL image or image path.

    Note: User-uploaded demonstration images are evaluated in memory only and must
    never be added automatically to the research training split.
    """
    tfm = transform if transform is not None else build_classifier_transform()
    names = class_names if class_names is not None else list(DEFAULT_CLASS_NAMES)
    resolved_device = (
        torch.device(device) if device is not None else next(model.parameters()).device
    )

    if isinstance(image_or_path, Image.Image):
        pil_img = image_or_path.convert("RGB")
    else:
        with Image.open(image_or_path) as raw:
            pil_img = raw.convert("RGB")

    input_tensor = tfm(pil_img).unsqueeze(0).to(resolved_device)
    model.eval()
    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=1)[0].detach().cpu().tolist()

    predicted_class = 1 if probs[1] > probs[0] else 0
    return {
        "predicted_class": predicted_class,
        "predicted_label": names[predicted_class],
        "confidence": float(probs[predicted_class]),
        "probabilities": {
            names[0]: float(probs[0]),
            names[1]: float(probs[1]),
        },
        "decision_rule": "argmax(softmax(logits))",
    }


def _read_json_if_exists(path: Path) -> dict[str, Any] | None:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def get_comparison_dashboard_data() -> dict[str, Any]:
    """Return actual saved experiment metrics and explicit availability flags for the UI.

    Never returns placeholder or fabricated Model B metrics.
    """
    model_a_available = BASELINE_CHECKPOINT_PATH.is_file()
    model_b_available = AUGMENTED_CHECKPOINT_PATH.is_file()
    final_comparison_csv = FINAL_RESULTS_DIR / "model_comparison.csv"
    comparison_available = final_comparison_csv.is_file() and model_b_available

    return {
        "model_a": {
            "checkpoint_available": model_a_available,
            "checkpoint_expected_path": "models/baseline/baseline_resnet18.pth",
            "config": _read_json_if_exists(BASELINE_RESULTS_DIR / "model_a_config.json"),
            "colab_published_metrics": _read_json_if_exists(BASELINE_RESULTS_DIR / "colab_published_metrics.json"),
            "local_validation_metrics": _read_json_if_exists(BASELINE_RESULTS_DIR / "local_validation_metrics.json"),
        },
        "phase4_quality_review": _read_json_if_exists(SYNTHETIC_METADATA_DIR / "phase4_review_summary.json"),
        "model_b": {
            "checkpoint_available": model_b_available,
            "checkpoint_expected_path": "models/augmented/model_b_resnet18.pth",
            "validation_metrics": _read_json_if_exists(MODEL_B_RESULTS_DIR / "validation_metrics.json"),
            "status_message": (
                "Available"
                if model_b_available
                else "Not available — Model B has not been trained (0 of 8 Stage C synthetic candidates passed human quality review)."
            ),
        },
        "final_comparison": {
            "available": comparison_available,
            "comparison_csv_expected_path": "results/final/model_comparison.csv",
            "status_message": (
                "Available"
                if comparison_available
                else "Not available — Model A vs Model B comparison has not been completed because Model B has not been trained."
            ),
        },
    }
