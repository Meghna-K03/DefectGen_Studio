"""Controlled DIAG-inspired SDXL 1.0 Inpainting utilities for DefectGen Studio.

This module implements Phase 3 data safeguards, mask polarity/area validation,
controlled geometry transforms, reproducible pair sampling, metadata persistence,
contact-sheet rendering, and cloud storage export helpers (Kaggle & Google Colab).

It does NOT download or run SDXL weights on import, so all data, mask, geometry,
and metadata logic can be unit-tested safely on CPU without a GPU.
"""

from __future__ import annotations

import json
import os
import platform
import random
import shutil
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from config.paths import (
    DATASET_ROOT,
    PROJECT_ROOT,
    SYNTHETIC_DATA_DIR,
    SYNTHETIC_GENERATED_DIR,
    SYNTHETIC_MASKS_DIR,
    SYNTHETIC_METADATA_DIR,
    SYNTHETIC_PILOT_REPORTS_DIR,
    SYNTHETIC_SOURCES_DIR,
    TEST_SPLIT_CSV,
    TRAIN_SPLIT_CSV,
    VAL_SPLIT_CSV,
    resolve_dataset_file,
)

# -----------------------------------------------------------------------------
# Authoritative Phase 3 Constants (Implementation Plan V2)
# -----------------------------------------------------------------------------

PRIMARY_MODEL_ID = "diffusers/stable-diffusion-xl-1.0-inpainting-0.1"

OFFICIAL_DIAG_PROMPTS: dict[str, str] = {
    "diag_copper_scratches": "copper metal scratches",
    "diag_white_marks": "white marks on the wall",
}

OFFICIAL_DIAG_NEGATIVE_PROMPT = "smooth, plain, black, dark, shadow"

DOMAIN_COMMUTATOR_PROMPT = (
    "A narrow realistic scratch on a dark copper-coloured electrical commutator surface, "
    "subtle exposed lighter metal, fine irregular abrasion edges, naturally integrated "
    "with the existing rough metal texture, realistic scale, close-up industrial inspection photo."
)

# Official DIAG reference generation hyperparameters (hold fixed during Stage A geometry test)
OFFICIAL_DIAG_SETTINGS: dict[str, Any] = {
    "steps": 30,
    "guidance_scale": 20.0,
    "strength": 0.99,
    "padding_mask_crop": 2,
    "model_resolution": 1024,
}

# Authoritative Phase 1 split counts (Implementation Plan V2 Section 4)
EXPECTED_TRAIN_TOTAL = 1864
EXPECTED_TRAIN_CLEAN = 1667
EXPECTED_TRAIN_DEFECTIVE = 197

# Default mask area filter grounded in KolektorSDD2 training mask distribution:
# 183 of 197 defective train masks fall in [0.002, 0.25]; rejects 13 tiny specks (<0.2%)
# and 1 oversized mask (>25%).
DEFAULT_MIN_MASK_AREA_RATIO = 0.002
DEFAULT_MAX_MASK_AREA_RATIO = 0.25

# Required metadata columns (Plan V2 Section 7 + Prompt 4 provenance fields)
METADATA_COLUMNS: list[str] = [
    "batch_id",
    "synthetic_image_name",
    "synthetic_label",
    "source_image_name",
    "source_label",
    "source_split",
    "mask_source_name",
    "mask_label",
    "model_id",
    "method",
    "geometry_mode",
    "prompt",
    "negative_prompt",
    "seed",
    "steps",
    "guidance_scale",
    "strength",
    "padding_mask_crop",
    "model_resolution",
    "output_resolution",
    "mask_area_ratio",
    "timestamp",
    "review_status",
    "generated_relpath",
    "source_relpath",
    "mask_relpath",
]


# -----------------------------------------------------------------------------
# 1. Runtime & GPU Verification
# -----------------------------------------------------------------------------

def detect_runtime_environment() -> dict[str, Any]:
    """Inspect current runtime platform (Kaggle, Colab, or Local) and GPU details."""
    if Path("/kaggle/working").exists() or "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
        runtime = "kaggle"
    elif "COLAB_RELEASE_TAG" in os.environ or Path("/content").exists():
        runtime = "colab"
    else:
        runtime = "local"

    info: dict[str, Any] = {
        "runtime": runtime,
        "os": platform.platform(),
        "python": platform.python_version(),
        "cuda_available": False,
        "gpu_name": None,
        "gpu_vram_gb": 0.0,
        "packages": {},
    }

    for pkg in ("torch", "torchvision", "diffusers", "transformers", "accelerate", "safetensors", "PIL", "skimage"):
        try:
            mod = __import__(pkg)
            info["packages"][pkg] = getattr(mod, "__version__", "installed")
        except ImportError:
            info["packages"][pkg] = None

    try:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            props = torch.cuda.get_device_properties(0)
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
    except ImportError:
        pass

    return info


def assert_sdxl_gpu_ready(
    min_vram_gb: float = 10.0,
    allow_low_vram: bool = False,
) -> dict[str, Any]:
    """Guard against accidentally running SDXL 1.0 Inpainting on CPU or 6 GB local laptop GPUs."""
    env = detect_runtime_environment()
    if not env["cuda_available"]:
        raise RuntimeError(
            "No CUDA GPU detected. SDXL 1.0 Inpainting must be executed on a cloud GPU "
            "(Kaggle P100 16 GB or Google Colab T4/L4)."
        )
    if env["gpu_vram_gb"] < min_vram_gb and not allow_low_vram:
        raise RuntimeError(
            f"Detected GPU '{env['gpu_name']}' with {env['gpu_vram_gb']} GB VRAM "
            f"(minimum required: {min_vram_gb:.1f} GB). Do NOT run SDXL on the local 6 GB "
            "RTX 4050 laptop GPU. Run this notebook on Kaggle (P100) or Google Colab (T4/L4)."
        )
    return env


# -----------------------------------------------------------------------------
# 2. Training-Only Data Loading & Strict Leakage Prevention
# -----------------------------------------------------------------------------

def load_validated_train_split(
    train_csv: Path = TRAIN_SPLIT_CSV,
    dataset_root: Path = DATASET_ROOT,
    val_csv: Path | None = VAL_SPLIT_CSV,
    test_csv: Path | None = TEST_SPLIT_CSV,
) -> pd.DataFrame:
    """Load and strictly validate ``train.csv`` for Phase 3 generation.

    Enforces:
    - Exact Phase 1 counts: 1,864 rows (1,667 label 0, 197 label 1).
    - Every row has ``split == 'train'``.
    - Binary labels strictly in ``{0, 1}`` with no nulls or duplicate image names.
    - Unpaired copy files (e.g. ``10301 (copy).png``) are excluded.
    - Zero filename overlap with validation/test manifests (filename check only;
      validation and test image files are never opened).
    - Every training image and mask resolves cleanly under ``dataset_root``.
    """
    train_csv = Path(train_csv)
    if not train_csv.is_file():
        raise FileNotFoundError(f"Training split CSV not found: {train_csv}")

    df = pd.read_csv(train_csv)
    required_cols = {"split", "image_name", "mask_name", "image_path", "mask_path", "label", "width", "height", "positive_mask_pixels"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"train.csv is missing required columns: {sorted(missing_cols)}")

    # Reject any row outside split == 'train'
    non_train = df[df["split"].astype(str).str.strip().str.lower() != "train"]
    if len(non_train) > 0:
        raise ValueError(f"Found {len(non_train)} non-training rows in train.csv; aborting to prevent leakage.")

    if df[["image_name", "mask_name", "label"]].isna().any().any():
        raise ValueError("train.csv contains null values in image_name, mask_name, or label.")

    if df["image_name"].duplicated().any():
        raise ValueError("train.csv contains duplicate image_name entries.")

    if df["image_name"].astype(str).str.contains("copy", case=False).any():
        raise ValueError("train.csv contains an excluded '(copy)' file.")

    labels = pd.to_numeric(df["label"], errors="coerce")
    if labels.isna().any() or not set(labels.unique()).issubset({0, 1}):
        raise ValueError(f"Invalid label values in train.csv: {df['label'].unique().tolist()}")
    df["label"] = labels.astype(int)

    n_total = len(df)
    n_clean = int((df["label"] == 0).sum())
    n_defective = int((df["label"] == 1).sum())
    if (n_total, n_clean, n_defective) != (EXPECTED_TRAIN_TOTAL, EXPECTED_TRAIN_CLEAN, EXPECTED_TRAIN_DEFECTIVE):
        raise ValueError(
            f"Unexpected train.csv counts: total={n_total}, clean={n_clean}, defective={n_defective}. "
            f"Expected ({EXPECTED_TRAIN_TOTAL}, {EXPECTED_TRAIN_CLEAN}, {EXPECTED_TRAIN_DEFECTIVE})."
        )

    # Defensive filename-only leakage check against val/test manifests (never opens val/test images)
    train_names = set(df["image_name"].astype(str))
    for split_label, other_csv in (("validation", val_csv), ("official_test", test_csv)):
        if other_csv is not None and Path(other_csv).is_file():
            other_df = pd.read_csv(other_csv, usecols=["image_name"])
            overlap = train_names.intersection(set(other_df["image_name"].astype(str)))
            if overlap:
                raise RuntimeError(
                    f"Data leakage detected! {len(overlap)} image(s) overlap with {split_label}: {sorted(overlap)[:5]}"
                )

    # Resolve every training image and mask path under DATASET_ROOT
    resolved_imgs: list[str] = []
    resolved_masks: list[str] = []
    for _, row in df.iterrows():
        img_p = resolve_dataset_file(
            row["image_path"], split_folder="train", filename=row["image_name"], dataset_root=dataset_root
        )
        mask_p = resolve_dataset_file(
            row["mask_path"], split_folder="train", filename=row["mask_name"], dataset_root=dataset_root
        )
        resolved_imgs.append(str(img_p))
        resolved_masks.append(str(mask_p))

    df = df.copy()
    df["resolved_image_path"] = resolved_imgs
    df["resolved_mask_path"] = resolved_masks
    df["mask_area_ratio"] = df["positive_mask_pixels"] / (df["width"] * df["height"])
    return df


# -----------------------------------------------------------------------------
# 3. Mask Polarity & Area Validation
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class MaskValidationReport:
    mask_path: str
    width: int
    height: int
    white_pixels: int
    total_pixels: int
    area_ratio: float
    bbox: tuple[int, int, int, int] | None
    is_valid: bool
    reason: str


def load_and_validate_mask(
    mask_path: str | Path,
    target_size: tuple[int, int] | None = None,
    min_area_ratio: float = DEFAULT_MIN_MASK_AREA_RATIO,
    max_area_ratio: float = DEFAULT_MAX_MASK_AREA_RATIO,
    threshold: int = 128,
) -> tuple[Image.Image, MaskValidationReport]:
    """Load a binary mask (white=255 inpaint area, black=0 preserve) and validate area & polarity.

    If ``target_size=(W, H)`` is given and differs from the mask's native size,
    resizes using ``NEAREST`` interpolation and re-binarizes to guarantee exact
    pixel alignment with the paired clean source image.
    """
    with Image.open(mask_path) as raw:
        mask_l = raw.convert("L")

    if target_size is not None and mask_l.size != target_size:
        mask_l = mask_l.resize(target_size, Image.Resampling.NEAREST)

    arr = np.asarray(mask_l, dtype=np.uint8)
    binary = np.where(arr >= threshold, 255, 0).astype(np.uint8)
    binary_img = Image.fromarray(binary, mode="L")

    w, h = binary_img.size
    total_px = w * h
    white_px = int((binary == 255).sum())
    area_ratio = float(white_px / total_px) if total_px > 0 else 0.0

    ys, xs = np.where(binary == 255)
    bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if len(xs) > 0 else None

    if white_px == 0:
        valid, reason = False, "Blank mask (0 white pixels)."
    elif white_px == total_px:
        valid, reason = False, "Inverted or full-white mask (100% white pixels)."
    elif area_ratio < min_area_ratio:
        valid, reason = False, f"Mask too small ({area_ratio:.5f} < {min_area_ratio:.5f}; {white_px} px)."
    elif area_ratio > max_area_ratio:
        valid, reason = False, f"Mask too large ({area_ratio:.5f} > {max_area_ratio:.5f}; {white_px} px)."
    else:
        valid, reason = True, "OK"

    report = MaskValidationReport(
        mask_path=str(mask_path),
        width=w,
        height=h,
        white_pixels=white_px,
        total_pixels=total_px,
        area_ratio=area_ratio,
        bbox=bbox,
        is_valid=valid,
        reason=reason,
    )
    return binary_img, report


def filter_valid_defect_masks(
    train_df: pd.DataFrame,
    min_area_ratio: float = DEFAULT_MIN_MASK_AREA_RATIO,
    max_area_ratio: float = DEFAULT_MAX_MASK_AREA_RATIO,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filter label=1 training rows to valid, non-empty, non-excessive defect masks."""
    defective_df = train_df[train_df["label"] == 1].copy()
    valid_rows = []
    rejected_rows = []

    for _, row in defective_df.iterrows():
        _, rep = load_and_validate_mask(
            row["resolved_mask_path"],
            min_area_ratio=min_area_ratio,
            max_area_ratio=max_area_ratio,
        )
        entry = row.to_dict()
        entry["validated_white_pixels"] = rep.white_pixels
        entry["validated_area_ratio"] = rep.area_ratio
        entry["mask_validation_reason"] = rep.reason
        if rep.is_valid:
            valid_rows.append(entry)
        else:
            rejected_rows.append(entry)

    return pd.DataFrame(valid_rows).reset_index(drop=True), pd.DataFrame(rejected_rows).reset_index(drop=True)


def select_source_mask_pairs(
    train_df: pd.DataFrame,
    n_pairs: int,
    seed: int = 42,
    min_area_ratio: float = DEFAULT_MIN_MASK_AREA_RATIO,
    max_area_ratio: float = DEFAULT_MAX_MASK_AREA_RATIO,
    exclude_sources: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Deterministically sample unique label-0 training sources paired with valid label-1 training masks."""
    clean_df = train_df[train_df["label"] == 0].copy()
    if exclude_sources:
        clean_df = clean_df[~clean_df["image_name"].isin(exclude_sources)].copy()

    valid_masks_df, _ = filter_valid_defect_masks(
        train_df, min_area_ratio=min_area_ratio, max_area_ratio=max_area_ratio
    )

    if len(clean_df) < n_pairs:
        raise ValueError(f"Requested {n_pairs} unique clean sources, but only {len(clean_df)} available.")
    if len(valid_masks_df) == 0:
        raise ValueError("No valid defective masks passed area/polarity filtering.")

    rng = random.Random(seed)
    clean_indices = list(range(len(clean_df)))
    mask_indices = list(range(len(valid_masks_df)))
    rng.shuffle(clean_indices)
    rng.shuffle(mask_indices)

    pairs: list[dict[str, Any]] = []
    for i in range(n_pairs):
        src_row = clean_df.iloc[clean_indices[i]]
        msk_row = valid_masks_df.iloc[mask_indices[i % len(mask_indices)]]

        assert int(src_row["label"]) == 0, "Source image must have label 0."
        assert int(msk_row["label"]) == 1, "Mask template must come from a label 1 image."
        assert str(src_row["split"]).lower() == "train" and str(msk_row["split"]).lower() == "train"
        assert src_row["image_name"] != msk_row["image_name"], "Source and mask must come from different images."

        pairs.append({
            "pair_index": i,
            "source_image_name": str(src_row["image_name"]),
            "source_image_path": str(src_row["resolved_image_path"]),
            "source_label": 0,
            "source_split": "train",
            "mask_source_name": str(msk_row["mask_name"]),
            "mask_source_image_name": str(msk_row["image_name"]),
            "mask_source_path": str(msk_row["resolved_mask_path"]),
            "mask_label": 1,
            "mask_area_ratio": float(msk_row["validated_area_ratio"]),
        })
    return pairs


# -----------------------------------------------------------------------------
# 4. Controlled Geometry Preprocessing & Postprocessing
# -----------------------------------------------------------------------------

SUPPORTED_GEOMETRIES = ("diag_square_1024", "aspect_padded_1024", "mask_crop_1024")


def prepare_inpaint_inputs(
    source_image: Image.Image,
    aligned_binary_mask: Image.Image,
    geometry_mode: str = "aspect_padded_1024",
    model_resolution: int = 1024,
    crop_context_scale: float = 3.0,
    min_crop_size: int = 128,
) -> tuple[Image.Image, Image.Image, dict[str, Any]]:
    """Transform aligned (source_image, binary_mask) into SDXL inpainting inputs.

    Geometry modes:
    - ``diag_square_1024``: Official DIAG direct square stretch to 1024x1024.
    - ``aspect_padded_1024``: Aspect-ratio-preserving scale to fit 1024, centered on
      a 1024x1024 black canvas (mask padded with 0 so padding is never edited).
    - ``mask_crop_1024``: Optional square context crop centered on the mask bounding
      box (no aspect-ratio distortion), scaled to 1024x1024.
    """
    if geometry_mode not in SUPPORTED_GEOMETRIES:
        raise ValueError(f"Unsupported geometry_mode '{geometry_mode}'. Choose from {SUPPORTED_GEOMETRIES}.")

    src_rgb = source_image.convert("RGB")
    msk_l = aligned_binary_mask.convert("L")
    if src_rgb.size != msk_l.size:
        raise ValueError(f"Source size {src_rgb.size} != mask size {msk_l.size}; align mask first.")

    orig_w, orig_h = src_rgb.size
    target = (model_resolution, model_resolution)

    if geometry_mode == "diag_square_1024":
        model_img = src_rgb.resize(target, Image.Resampling.LANCZOS)
        model_msk = msk_l.resize(target, Image.Resampling.NEAREST).point(lambda p: 255 if p >= 128 else 0)
        info = {
            "geometry_mode": geometry_mode,
            "orig_size": (orig_w, orig_h),
            "model_resolution": target,
        }
        return model_img, model_msk, info

    if geometry_mode == "aspect_padded_1024":
        scale = min(model_resolution / orig_w, model_resolution / orig_h)
        scaled_w = max(8, int(round(orig_w * scale)))
        scaled_h = max(8, int(round(orig_h * scale)))

        resized_img = src_rgb.resize((scaled_w, scaled_h), Image.Resampling.LANCZOS)
        resized_msk = msk_l.resize((scaled_w, scaled_h), Image.Resampling.NEAREST).point(
            lambda p: 255 if p >= 128 else 0
        )

        left = (model_resolution - scaled_w) // 2
        top = (model_resolution - scaled_h) // 2

        canvas_img = Image.new("RGB", target, (0, 0, 0))
        canvas_msk = Image.new("L", target, 0)
        canvas_img.paste(resized_img, (left, top))
        canvas_msk.paste(resized_msk, (left, top))

        info = {
            "geometry_mode": geometry_mode,
            "orig_size": (orig_w, orig_h),
            "model_resolution": target,
            "scaled_size": (scaled_w, scaled_h),
            "paste_box": (left, top, left + scaled_w, top + scaled_h),
        }
        return canvas_img, canvas_msk, info

    # geometry_mode == "mask_crop_1024"
    msk_arr = np.asarray(msk_l, dtype=np.uint8)
    ys, xs = np.where(msk_arr >= 128)
    if len(xs) == 0:
        raise ValueError("Cannot construct mask_crop_1024 for a blank mask.")

    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    bw, bh = x1 - x0, y1 - y0
    side = int(round(max(bw, bh) * crop_context_scale))
    side = max(side, min_crop_size)
    side = min(side, max(orig_w, orig_h))

    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    crop_x0 = int(round(cx - side / 2.0))
    crop_y0 = int(round(cy - side / 2.0))
    crop_x1 = crop_x0 + side
    crop_y1 = crop_y0 + side

    # Clamp inside image bounds where possible; pad with black only if crop exceeds an axis
    if side <= orig_w:
        crop_x0 = max(0, min(crop_x0, orig_w - side))
        crop_x1 = crop_x0 + side
    if side <= orig_h:
        crop_y0 = max(0, min(crop_y0, orig_h - side))
        crop_y1 = crop_y0 + side

    # Build exact square crop with valid intersection
    valid_x0, valid_y0 = max(0, crop_x0), max(0, crop_y0)
    valid_x1, valid_y1 = min(orig_w, crop_x1), min(orig_h, crop_y1)
    paste_x0, paste_y0 = valid_x0 - crop_x0, valid_y0 - crop_y0

    sq_img = Image.new("RGB", (side, side), (0, 0, 0))
    sq_msk = Image.new("L", (side, side), 0)
    sq_img.paste(src_rgb.crop((valid_x0, valid_y0, valid_x1, valid_y1)), (paste_x0, paste_y0))
    sq_msk.paste(msk_l.crop((valid_x0, valid_y0, valid_x1, valid_y1)), (paste_x0, paste_y0))

    model_img = sq_img.resize(target, Image.Resampling.LANCZOS)
    model_msk = sq_msk.resize(target, Image.Resampling.NEAREST).point(lambda p: 255 if p >= 128 else 0)

    info = {
        "geometry_mode": geometry_mode,
        "orig_size": (orig_w, orig_h),
        "model_resolution": target,
        "crop_side": side,
        "valid_src_box": (valid_x0, valid_y0, valid_x1, valid_y1),
        "valid_sq_box": (
            paste_x0,
            paste_y0,
            paste_x0 + (valid_x1 - valid_x0),
            paste_y0 + (valid_y1 - valid_y0),
        ),
    }
    return model_img, model_msk, info


def restore_inpaint_output(
    generated_model_image: Image.Image,
    source_image: Image.Image,
    aligned_binary_mask: Image.Image,
    transform_info: dict[str, Any],
) -> Image.Image:
    """Map SDXL 1024x1024 output back to the exact original source image dimensions ``(W, H)``."""
    mode = transform_info["geometry_mode"]
    orig_w, orig_h = transform_info["orig_size"]
    gen_rgb = generated_model_image.convert("RGB")

    if mode == "diag_square_1024":
        return gen_rgb.resize((orig_w, orig_h), Image.Resampling.LANCZOS)

    if mode == "aspect_padded_1024":
        cropped = gen_rgb.crop(transform_info["paste_box"])
        return cropped.resize((orig_w, orig_h), Image.Resampling.LANCZOS)

    if mode == "mask_crop_1024":
        side = int(transform_info["crop_side"])
        restored_sq = gen_rgb.resize((side, side), Image.Resampling.LANCZOS)
        valid_patch = restored_sq.crop(transform_info["valid_sq_box"])
        vx0, vy0, vx1, vy1 = transform_info["valid_src_box"]
        # Composite strictly inside the binary mask so outside-mask pixels stay exact
        full_gen = source_image.convert("RGB").copy()
        full_gen.paste(valid_patch, (vx0, vy0))
        mask_l = aligned_binary_mask.convert("L").point(lambda p: 255 if p >= 128 else 0)
        return Image.composite(full_gen, source_image.convert("RGB"), mask_l)

    raise ValueError(f"Unknown geometry_mode in transform_info: {mode}")


# -----------------------------------------------------------------------------
# 5. Batch Directories, Metadata Persistence & Integrity Checks
# -----------------------------------------------------------------------------

def create_unique_batch_id(
    prefix: str,
    synthetic_root: Path = SYNTHETIC_DATA_DIR,
    extra_roots: list[Path | None] | None = None,
) -> str:
    """Create a unique sequential batch ID (e.g. ``prompt_diag_001``) that never overwrites prior runs.

    Checks both ``synthetic_root`` and any persistent mirror roots (e.g., Google Drive)
    so fresh Colab sessions never collide with previously saved batches.
    """
    roots = [Path(synthetic_root)]
    if extra_roots:
        for r in extra_roots:
            if r is not None:
                roots.append(Path(r))

    (Path(synthetic_root) / "generated").mkdir(parents=True, exist_ok=True)
    idx = 1
    while True:
        candidate = f"{prefix}_{idx:03d}"
        exists_anywhere = any(
            (r / "generated" / candidate).exists()
            or (r / "metadata" / f"generation_metadata_{candidate}.csv").exists()
            for r in roots
        )
        if not exists_anywhere:
            return candidate
        idx += 1


def create_batch_dirs(batch_id: str, synthetic_root: Path = SYNTHETIC_DATA_DIR) -> dict[str, Path]:
    """Create non-overwriting subdirectories for a generation batch under ``synthetic_data/``."""
    root = Path(synthetic_root)
    dirs = {
        "generated": root / "generated" / batch_id,
        "sources": root / "sources" / batch_id,
        "masks": root / "masks" / batch_id,
        "metadata": root / "metadata",
        "pilot_reports": root / "pilot_reports",
    }
    for key in ("generated", "sources", "masks"):
        dirs[key].mkdir(parents=True, exist_ok=False)
    dirs["metadata"].mkdir(parents=True, exist_ok=True)
    dirs["pilot_reports"].mkdir(parents=True, exist_ok=True)
    return dirs


def build_metadata_record(
    *,
    batch_id: str,
    synthetic_image_name: str,
    source_image_name: str,
    mask_source_name: str,
    geometry_mode: str,
    prompt: str,
    negative_prompt: str,
    seed: int,
    steps: int,
    guidance_scale: float,
    strength: float,
    padding_mask_crop: int | None,
    model_resolution: tuple[int, int] | int,
    output_resolution: tuple[int, int],
    mask_area_ratio: float,
    model_id: str = PRIMARY_MODEL_ID,
    method: str = "DIAG-inspired SDXL 1.0 Inpainting (training-free)",
) -> dict[str, Any]:
    """Build one validated metadata row conforming to Implementation Plan V2 Section 7."""
    if isinstance(model_resolution, int):
        model_res_str = f"{model_resolution}x{model_resolution}"
    else:
        model_res_str = f"{model_resolution[0]}x{model_resolution[1]}"
    out_res_str = f"{output_resolution[0]}x{output_resolution[1]}"

    return {
        "batch_id": batch_id,
        "synthetic_image_name": synthetic_image_name,
        "synthetic_label": 1,
        "source_image_name": source_image_name,
        "source_label": 0,
        "source_split": "train",
        "mask_source_name": mask_source_name,
        "mask_label": 1,
        "model_id": model_id,
        "method": method,
        "geometry_mode": geometry_mode,
        "prompt": prompt,
        "negative_prompt": negative_prompt,
        "seed": int(seed),
        "steps": int(steps),
        "guidance_scale": float(guidance_scale),
        "strength": float(strength),
        "padding_mask_crop": padding_mask_crop,
        "model_resolution": model_res_str,
        "output_resolution": out_res_str,
        "mask_area_ratio": round(float(mask_area_ratio), 6),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "review_status": "pending",
        "generated_relpath": f"generated/{batch_id}/{synthetic_image_name}",
        "source_relpath": f"sources/{batch_id}/{synthetic_image_name}",
        "mask_relpath": f"masks/{batch_id}/{synthetic_image_name}",
    }


def save_generation_metadata(
    records: list[dict[str, Any]],
    batch_id: str,
    synthetic_root: Path = SYNTHETIC_DATA_DIR,
) -> tuple[Path, Path]:
    """Save per-batch metadata CSV and append safely to master ``generation_metadata.csv``."""
    meta_dir = Path(synthetic_root) / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)

    batch_df = pd.DataFrame(records, columns=METADATA_COLUMNS)
    if batch_df["synthetic_image_name"].duplicated().any():
        raise ValueError(f"Duplicate synthetic_image_name detected in batch '{batch_id}'.")

    batch_csv = meta_dir / f"generation_metadata_{batch_id}.csv"
    batch_df.to_csv(batch_csv, index=False)

    master_csv = meta_dir / "generation_metadata.csv"
    if master_csv.is_file():
        existing_df = pd.read_csv(master_csv)
        combined = pd.concat([existing_df, batch_df], ignore_index=True)
    else:
        combined = batch_df

    if combined["synthetic_image_name"].duplicated().any():
        raise ValueError("Duplicate synthetic_image_name detected across master generation_metadata.csv.")

    combined.to_csv(master_csv, index=False)
    return master_csv, batch_csv


def validate_batch_integrity(
    batch_id: str,
    synthetic_root: Path = SYNTHETIC_DATA_DIR,
    train_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Verify Phase 3 completion gate for a saved batch."""
    root = Path(synthetic_root)
    batch_csv = root / "metadata" / f"generation_metadata_{batch_id}.csv"
    if not batch_csv.is_file():
        raise FileNotFoundError(f"Batch metadata CSV missing: {batch_csv}")

    df = pd.read_csv(batch_csv)
    assert len(df) > 0, "Batch metadata is empty."
    assert not df["synthetic_image_name"].duplicated().any(), "Duplicate synthetic filenames."
    assert (df["source_label"] == 0).all(), "Every source_label must be 0."
    assert (df["mask_label"] == 1).all(), "Every mask_label must be 1."
    assert (df["synthetic_label"] == 1).all(), "Every synthetic_label must be 1."
    assert (df["source_split"] == "train").all(), "Every source_split must be 'train'."
    assert (df["review_status"] == "pending").all(), "Auto-acceptance is forbidden; review_status must be 'pending'."

    if train_df is not None:
        clean_set = set(train_df.loc[train_df["label"] == 0, "image_name"].astype(str))
        mask_set = set(train_df.loc[train_df["label"] == 1, "mask_name"].astype(str))
        assert set(df["source_image_name"]).issubset(clean_set), "Source image outside label-0 train set!"
        assert set(df["mask_source_name"]).issubset(mask_set), "Mask template outside label-1 train set!"

    for _, row in df.iterrows():
        gen_p = root / row["generated_relpath"]
        src_p = root / row["source_relpath"]
        msk_p = root / row["mask_relpath"]
        for p in (gen_p, src_p, msk_p):
            if not p.is_file():
                raise FileNotFoundError(f"Missing batch asset: {p}")
        with Image.open(gen_p) as g, Image.open(src_p) as s, Image.open(msk_p) as m:
            assert g.size == s.size == m.size, (
                f"Dimension mismatch for {row['synthetic_image_name']}: gen={g.size}, src={s.size}, mask={m.size}"
            )

    return {
        "batch_id": batch_id,
        "num_candidates": int(len(df)),
        "all_files_readable": True,
        "all_dimensions_match": True,
        "all_train_only": True,
        "all_pending_review": True,
    }


def _is_same_path(path_a: Path, path_b: Path) -> bool:
    """Return True if two paths refer to the same filesystem location."""
    try:
        return path_a.resolve() == path_b.resolve()
    except OSError:
        return False


def sync_batch_to_persistent_storage(
    batch_id: str,
    synthetic_root: Path = SYNTHETIC_DATA_DIR,
    colab_drive_root: Path | None = None,
    kaggle_export_dir: Path | None = None,
) -> dict[str, str]:
    """Persist finished batch artifacts beyond ephemeral session storage (Colab Drive / Kaggle ZIP).

    Safely handles running directly inside Google Drive (skips self-copying to avoid
    ``shutil.SameFileError``) and preserves all previously saved batches and metadata:
    - Copies only the current ``batch_id`` subfolders, per-batch metadata CSV,
      and per-batch comparison PNG (never clobbers other stages' files).
    - Safely merges the current batch into Drive's master ``generation_metadata.csv``
      instead of overwriting prior rows (e.g., preserving Stage A & B when syncing Stage C).
    """
    root = Path(synthetic_root).resolve()
    saved_targets: dict[str, str] = {}

    batch_meta_file = root / "metadata" / f"generation_metadata_{batch_id}.csv"
    batch_report_file = root / "pilot_reports" / f"{batch_id}_comparison.png"
    env_file = root / "metadata" / "phase3_environment.json"

    # 1. Google Colab Drive mirror (when mounted)
    if colab_drive_root is not None and Path(colab_drive_root).parent.exists():
        dst_root = (Path(colab_drive_root) / "synthetic_data").resolve()
        dst_meta_dir = dst_root / "metadata"
        dst_reports_dir = dst_root / "pilot_reports"

        if _is_same_path(root, dst_root):
            # Already writing directly inside Google Drive — do NOT copy files onto themselves
            dst_meta_dir.mkdir(parents=True, exist_ok=True)
            batch_env_dst = dst_meta_dir / f"phase3_environment_{batch_id}.json"
            if env_file.is_file() and not _is_same_path(env_file, batch_env_dst):
                shutil.copy2(env_file, batch_env_dst)

            saved_targets["colab_drive"] = str(dst_root)
            saved_targets["colab_drive_status"] = "already_in_drive_no_copy_needed"
            if batch_meta_file.is_file():
                saved_targets["colab_drive_batch_metadata"] = str(batch_meta_file)
            if batch_report_file.is_file():
                saved_targets["colab_drive_report"] = str(batch_report_file)
        else:
            for sub in ("generated", "sources", "masks"):
                src_sub = root / sub / batch_id
                dst_sub = dst_root / sub / batch_id
                if src_sub.is_dir() and not _is_same_path(src_sub, dst_sub):
                    dst_sub.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copytree(src_sub, dst_sub, dirs_exist_ok=True)

            dst_meta_dir.mkdir(parents=True, exist_ok=True)
            if batch_meta_file.is_file():
                dst_batch_meta = dst_meta_dir / batch_meta_file.name
                if not _is_same_path(batch_meta_file, dst_batch_meta):
                    shutil.copy2(batch_meta_file, dst_batch_meta)
                # Safely merge into Drive master generation_metadata.csv without overwriting prior stages
                drive_master_csv = dst_meta_dir / "generation_metadata.csv"
                new_df = pd.read_csv(batch_meta_file)
                if drive_master_csv.is_file():
                    existing_df = pd.read_csv(drive_master_csv)
                    merged = pd.concat([existing_df, new_df], ignore_index=True)
                    merged = merged.drop_duplicates(subset=["synthetic_image_name"], keep="first")
                    merged.to_csv(drive_master_csv, index=False)
                else:
                    new_df.to_csv(drive_master_csv, index=False)

            batch_env_dst = dst_meta_dir / f"phase3_environment_{batch_id}.json"
            if env_file.is_file() and not _is_same_path(env_file, batch_env_dst):
                shutil.copy2(env_file, batch_env_dst)

            dst_reports_dir.mkdir(parents=True, exist_ok=True)
            if batch_report_file.is_file():
                dst_batch_report = dst_reports_dir / batch_report_file.name
                if not _is_same_path(batch_report_file, dst_batch_report):
                    shutil.copy2(batch_report_file, dst_batch_report)

            saved_targets["colab_drive"] = str(dst_root)
            saved_targets["colab_drive_status"] = "mirrored_to_drive"
            if batch_meta_file.is_file():
                saved_targets["colab_drive_batch_metadata"] = str(dst_meta_dir / batch_meta_file.name)
            if batch_report_file.is_file():
                saved_targets["colab_drive_report"] = str(dst_reports_dir / batch_report_file.name)

    # 2. Kaggle / portable ZIP archive export
    if kaggle_export_dir is not None:
        exp_dir = Path(kaggle_export_dir)
        exp_dir.mkdir(parents=True, exist_ok=True)
        zip_path = exp_dir / f"{batch_id}_artifacts.zip"
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for sub in ("generated", "sources", "masks"):
                sub_dir = root / sub / batch_id
                if sub_dir.is_dir():
                    for f in sorted(sub_dir.glob("*")):
                        if f.is_file():
                            zf.write(f, arcname=f"synthetic_data/{sub}/{batch_id}/{f.name}")
            if batch_meta_file.is_file():
                zf.write(batch_meta_file, arcname=f"synthetic_data/metadata/{batch_meta_file.name}")
            master_csv = root / "metadata" / "generation_metadata.csv"
            if master_csv.is_file():
                zf.write(master_csv, arcname="synthetic_data/metadata/generation_metadata.csv")
            if batch_report_file.is_file():
                zf.write(batch_report_file, arcname=f"synthetic_data/pilot_reports/{batch_report_file.name}")
        saved_targets["export_zip"] = str(zip_path)

    return saved_targets


# -----------------------------------------------------------------------------
# 6. Visual Comparison Sheet Rendering
# -----------------------------------------------------------------------------

def save_ab_comparison_sheet(
    rows: list[dict[str, Any]],
    output_path: Path,
    title: str,
    col_a_label: str,
    col_b_label: str,
    also_copy_to: Path | None = None,
) -> Path:
    """Render a 4-column visual comparison sheet: Source | Mask | Variant A | Variant B."""
    if not rows:
        raise ValueError("No rows provided for A/B comparison sheet.")

    n = len(rows)
    fig, axes = plt.subplots(n, 4, figsize=(14, max(4, 4.2 * n)))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for i, row in enumerate(rows):
        src = Image.open(row["source_path"]).convert("RGB")
        msk = Image.open(row["mask_path"]).convert("L")
        img_a = Image.open(row["variant_a_path"]).convert("RGB")
        img_b = Image.open(row["variant_b_path"]).convert("RGB")

        axes[i, 0].imshow(src)
        axes[i, 0].set_title(f"Clean source\n{row['source_name']}", fontsize=9)

        axes[i, 1].imshow(msk, cmap="gray")
        axes[i, 1].set_title(f"Mask ({row['mask_area_ratio']*100:.2f}%)\n{row['mask_name']}", fontsize=9)

        axes[i, 2].imshow(img_a)
        axes[i, 2].set_title(f"{col_a_label}\nseed={row['seed']}", fontsize=9)

        axes[i, 3].imshow(img_b)
        axes[i, 3].set_title(f"{col_b_label}\nseed={row['seed']}", fontsize=9)

        for ax in axes[i]:
            ax.axis("off")

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    if also_copy_to is not None:
        also_copy_to = Path(also_copy_to)
        also_copy_to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(output_path, also_copy_to)

    return output_path


def save_pilot_contact_sheet(
    batch_csv: Path,
    synthetic_root: Path = SYNTHETIC_DATA_DIR,
    output_path: Path | None = None,
    also_copy_to: Path | None = None,
) -> Path:
    """Render a 3-column pilot contact sheet: Clean Source | Binary Mask | Generated Candidate."""
    root = Path(synthetic_root)
    df = pd.read_csv(batch_csv)
    n = len(df)
    if n == 0:
        raise ValueError(f"Empty batch CSV: {batch_csv}")

    fig, axes = plt.subplots(n, 3, figsize=(11, max(4, 3.8 * n)))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for i, (_, row) in enumerate(df.iterrows()):
        src = Image.open(root / row["source_relpath"]).convert("RGB")
        msk = Image.open(root / row["mask_relpath"]).convert("L")
        gen = Image.open(root / row["generated_relpath"]).convert("RGB")

        axes[i, 0].imshow(src)
        axes[i, 0].set_title(f"Source (label 0)\n{row['source_image_name']}", fontsize=9)

        axes[i, 1].imshow(msk, cmap="gray")
        axes[i, 1].set_title(
            f"Mask ({row['mask_area_ratio']*100:.2f}%)\n{row['mask_source_name']}", fontsize=9
        )

        axes[i, 2].imshow(gen)
        axes[i, 2].set_title(
            f"{row['synthetic_image_name']}\n{row['geometry_mode']} | seed={row['seed']}", fontsize=9
        )

        for ax in axes[i]:
            ax.axis("off")

    batch_id = str(df.iloc[0]["batch_id"])
    fig.suptitle(f"DefectGen Studio — Pilot Review Sheet ({batch_id}, n={n}, status=pending)", fontsize=11, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.98])

    if output_path is None:
        output_path = root / "pilot_reports" / f"{batch_id}_comparison.png"
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    if also_copy_to is not None:
        also_copy_to = Path(also_copy_to)
        also_copy_to.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(output_path, also_copy_to)

    return output_path
