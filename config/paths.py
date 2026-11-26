"""Centralized, portable path configuration for DefectGen Studio.

Works across Windows, Linux, Google Colab, and Kaggle without hardcoded
``/content`` paths. Override defaults with environment variables when needed:

- ``DEFECTGEN_PROJECT_ROOT``: repository root directory
- ``DEFECTGEN_DATASET_ROOT``: extracted KolektorSDD2 directory containing ``train/`` and ``test/``
"""

from __future__ import annotations

import os
from pathlib import Path, PurePosixPath


def get_project_root() -> Path:
    """Return the resolved project root directory."""
    env_root = os.environ.get("DEFECTGEN_PROJECT_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parent.parent


def get_dataset_root(project_root: Path | None = None) -> Path:
    """Return the resolved KolektorSDD2 dataset root directory."""
    env_dataset = os.environ.get("DEFECTGEN_DATASET_ROOT")
    if env_dataset:
        return Path(env_dataset).expanduser().resolve()
    root = project_root if project_root is not None else get_project_root()
    return (root / "data" / "raw" / "KolektorSDD2").resolve()


PROJECT_ROOT: Path = get_project_root()
DATASET_ROOT: Path = get_dataset_root(PROJECT_ROOT)

# Top-level project directories
DOCS_DIR: Path = PROJECT_ROOT / "docs"
CONFIG_DIR: Path = PROJECT_ROOT / "config"
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
SPLITS_DIR: Path = DATA_DIR / "splits"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"
EXPERIMENTS_DIR: Path = PROJECT_ROOT / "experiments"
LEGACY_ARCHIVE_DIR: Path = EXPERIMENTS_DIR / "archive" / "phase3_legacy"
APP_DIR: Path = PROJECT_ROOT / "app"

# Authoritative Phase 1 split manifests (read-only reference splits)
TRAIN_SPLIT_CSV: Path = SPLITS_DIR / "train.csv"
VAL_SPLIT_CSV: Path = SPLITS_DIR / "validation.csv"
TEST_SPLIT_CSV: Path = SPLITS_DIR / "test.csv"

# Synthetic data directories (Phases 3-4)
SYNTHETIC_DATA_DIR: Path = PROJECT_ROOT / "synthetic_data"
SYNTHETIC_GENERATED_DIR: Path = SYNTHETIC_DATA_DIR / "generated"
SYNTHETIC_SOURCES_DIR: Path = SYNTHETIC_DATA_DIR / "sources"
SYNTHETIC_MASKS_DIR: Path = SYNTHETIC_DATA_DIR / "masks"
SYNTHETIC_ACCEPTED_DIR: Path = SYNTHETIC_DATA_DIR / "accepted"
SYNTHETIC_REJECTED_DIR: Path = SYNTHETIC_DATA_DIR / "rejected"
SYNTHETIC_METADATA_DIR: Path = SYNTHETIC_DATA_DIR / "metadata"
SYNTHETIC_PILOT_REPORTS_DIR: Path = SYNTHETIC_DATA_DIR / "pilot_reports"

# Model checkpoint directories (Phases 2 & 5)
MODELS_DIR: Path = PROJECT_ROOT / "models"
BASELINE_MODEL_DIR: Path = MODELS_DIR / "baseline"
BASELINE_CHECKPOINT_PATH: Path = BASELINE_MODEL_DIR / "baseline_resnet18.pth"
AUGMENTED_MODEL_DIR: Path = MODELS_DIR / "augmented"
AUGMENTED_CHECKPOINT_PATH: Path = AUGMENTED_MODEL_DIR / "model_b_resnet18.pth"

# Experiment results directories (Phases 0, 5, 6)
RESULTS_DIR: Path = PROJECT_ROOT / "results"
BASELINE_RESULTS_DIR: Path = RESULTS_DIR / "baseline"
MODEL_B_RESULTS_DIR: Path = RESULTS_DIR / "model_b"
FINAL_RESULTS_DIR: Path = RESULTS_DIR / "final"


def to_dataset_relative_path(raw_path: str | Path, split_folder: str | None = None) -> PurePosixPath:
    """Convert a legacy Colab/absolute path or filename to a dataset-relative POSIX path.

    Examples:
        ``/content/KolektorSDD2/train/10613.png`` -> ``PurePosixPath("train/10613.png")``
        ``train/10613.png`` -> ``PurePosixPath("train/10613.png")``
        ``10613.png`` with ``split_folder="train"`` -> ``PurePosixPath("train/10613.png")``
    """
    normalized = str(raw_path).strip().replace("\\", "/")
    parts = [p for p in normalized.split("/") if p not in ("", ".")]

    for split_name in ("train", "test"):
        if split_name in parts:
            idx = len(parts) - 1 - parts[::-1].index(split_name)
            return PurePosixPath(*parts[idx:])

    filename = parts[-1] if parts else ""
    if split_folder:
        return PurePosixPath(split_folder.strip("/\\"), filename)
    return PurePosixPath(filename)


def resolve_dataset_file(
    raw_path: str | Path | None = None,
    *,
    split_folder: str | None = None,
    filename: str | None = None,
    dataset_root: Path | None = None,
    must_exist: bool = True,
) -> Path:
    """Resolve a KolektorSDD2 image or mask path under ``DATASET_ROOT``.

    Supports:
    - ``split_folder`` + ``filename`` (preferred from split CSV columns ``split``, ``image_name`` / ``mask_name``)
    - dataset-relative paths such as ``train/10613.png``
    - legacy Colab absolute paths such as ``/content/KolektorSDD2/train/10613.png``
    """
    root = (dataset_root if dataset_root is not None else get_dataset_root()).resolve()

    candidates: list[Path] = []
    if split_folder and filename:
        candidates.append(root / split_folder / filename)

    if raw_path is not None and str(raw_path).strip():
        rel = to_dataset_relative_path(raw_path, split_folder=split_folder)
        candidates.append(root.joinpath(*rel.parts))

    if not candidates:
        raise ValueError("Provide either (split_folder and filename) or raw_path.")

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    if must_exist:
        raise FileNotFoundError(
            f"Could not resolve dataset file under {root}. Checked: {[str(c) for c in candidates]}"
        )
    return candidates[0].resolve()
