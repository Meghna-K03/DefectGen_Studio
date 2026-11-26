"""Phase 4 single-reviewer quality review utilities for DefectGen Studio.

Implements the human quality-review workflow specified in Implementation Plan V2
(Section 8 and Prompt 4), adapted for a single human reviewer:
- Read-only Phase 3 provenance and leakage validation (train-only sources & masks).
- Advisory background-preservation diagnostics (unmasked-region SSIM and
  inside/outside-mask pixel difference). Metrics are strictly advisory and never
  trigger automatic acceptance or rejection.
- Resumable Accept / Reject / Pending decision logging to ``quality_review.csv``
  with mandatory written reasons for Accept and Reject decisions.
- Non-destructive folder synchronization (``accepted/`` and ``rejected/``) while
  keeping ``Pending`` candidates separate and excluded from ``accepted_metadata.csv``.
- Phase 4 completion gate: complete ONLY when all candidates in the batch have an
  Accept or Reject decision with a non-empty written reason (0 Pending).
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter

from config.paths import (
    DATASET_ROOT,
    SYNTHETIC_DATA_DIR,
    TEST_SPLIT_CSV,
    TRAIN_SPLIT_CSV,
    VAL_SPLIT_CSV,
)

DEFAULT_REVIEWER_NAME = "Rachana S"
DEFAULT_REVIEW_PROTOCOL = "single_reviewer"
VALID_DECISIONS = ("Accept", "Reject", "Pending")

HUMAN_REVIEW_RUBRIC: list[tuple[str, str, str]] = [
    (
        "1. Defect visibility",
        "A person can clearly identify the added defect at the original image scale.",
        "No visible defect, tiny ambiguous speck, or overly faint mark.",
    ),
    (
        "2. Industrial plausibility",
        "Looks like a plausible scratch/abrasion on the commutator surface.",
        "Looks painted, metallic foil, a sticker, an object, or artificial graphic.",
    ),
    (
        "3. Texture integration",
        "Edges and material appearance blend naturally with the original surface.",
        "Edit looks pasted on or material/lighting is inconsistent.",
    ),
    (
        "4. Mask alignment",
        "The defect appears in the intended inpainting region.",
        "Defect is outside the mask or unrelated areas changed.",
    ),
    (
        "5. Background preservation",
        "The rest of the source image is essentially preserved (check advisory SSIM).",
        "Unrelated texture, geometry, or large regions are distorted.",
    ),
]

REVIEW_COLUMNS: list[str] = [
    "batch_id",
    "synthetic_image_name",
    "source_image_name",
    "mask_source_name",
    "reviewer",
    "review_protocol",
    "decision",
    "reason",
    "review_timestamp_utc",
    "outside_mask_ssim",
    "ssim_backend",
    "inside_mask_mean_abs_diff",
    "outside_mask_mean_abs_diff",
]


# -----------------------------------------------------------------------------
# 1. Read-Only Provenance & Integrity Validation
# -----------------------------------------------------------------------------

def load_and_validate_phase3_batch(
    batch_id: str,
    synthetic_root: Path = SYNTHETIC_DATA_DIR,
    train_csv: Path = TRAIN_SPLIT_CSV,
    val_csv: Path | None = VAL_SPLIT_CSV,
    test_csv: Path | None = TEST_SPLIT_CSV,
) -> pd.DataFrame:
    """Load and validate a Phase 3 batch CSV before human review begins.

    Does not modify any Phase 3 files or generation metadata.
    """
    root = Path(synthetic_root)
    batch_csv = root / "metadata" / f"generation_metadata_{batch_id}.csv"
    if not batch_csv.is_file():
        raise FileNotFoundError(f"Batch generation metadata not found: {batch_csv}")

    df = pd.read_csv(batch_csv)
    required = {
        "batch_id",
        "synthetic_image_name",
        "synthetic_label",
        "source_image_name",
        "source_label",
        "source_split",
        "mask_source_name",
        "mask_label",
        "generated_relpath",
        "source_relpath",
        "mask_relpath",
    }
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(f"Batch metadata missing required columns: {sorted(missing_cols)}")

    if len(df) == 0:
        raise ValueError(f"Batch metadata is empty: {batch_csv}")
    if df["synthetic_image_name"].duplicated().any():
        raise ValueError("Duplicate synthetic_image_name found in batch metadata.")
    if not (df["batch_id"].astype(str) == str(batch_id)).all():
        raise ValueError("Metadata contains rows from an unexpected batch_id.")
    if not (df["source_label"].astype(int) == 0).all():
        raise ValueError("All source images must have source_label == 0.")
    if not (df["source_split"].astype(str).str.lower() == "train").all():
        raise ValueError("All source images must have source_split == 'train'.")
    if not (df["mask_label"].astype(int) == 1).all():
        raise ValueError("All mask templates must have mask_label == 1.")
    if not (df["synthetic_label"].astype(int) == 1).all():
        raise ValueError("All synthetic candidates must have synthetic_label == 1.")

    # Cross-check provenance against Phase 1 splits (filename-only; never opens val/test images)
    train_df = pd.read_csv(train_csv)
    clean_train_names = set(train_df.loc[train_df["label"] == 0, "image_name"].astype(str))
    defective_train_masks = set(train_df.loc[train_df["label"] == 1, "mask_name"].astype(str))
    if not set(df["source_image_name"].astype(str)).issubset(clean_train_names):
        raise RuntimeError("Data integrity error: one or more sources are outside label-0 train.csv!")
    if not set(df["mask_source_name"].astype(str)).issubset(defective_train_masks):
        raise RuntimeError("Data integrity error: one or more masks are outside label-1 train.csv!")

    for split_name, split_csv in (("validation", val_csv), ("official_test", test_csv)):
        if split_csv is not None and Path(split_csv).is_file():
            other_names = set(pd.read_csv(split_csv, usecols=["image_name"])["image_name"].astype(str))
            if set(df["source_image_name"].astype(str)) & other_names:
                raise RuntimeError(f"Leakage detected: candidate source appears in {split_name}!")

    # Verify every file exists, opens cleanly, and shares matching dimensions
    for _, row in df.iterrows():
        gen_p = root / row["generated_relpath"]
        src_p = root / row["source_relpath"]
        msk_p = root / row["mask_relpath"]
        for p in (gen_p, src_p, msk_p):
            if not p.is_file():
                raise FileNotFoundError(f"Missing Phase 3 file: {p}")
        with Image.open(gen_p) as g, Image.open(src_p) as s, Image.open(msk_p) as m:
            if not (g.size == s.size == m.size):
                raise ValueError(
                    f"Dimension mismatch for {row['synthetic_image_name']}: "
                    f"generated={g.size}, source={s.size}, mask={m.size}"
                )

    return df.reset_index(drop=True)


# -----------------------------------------------------------------------------
# 2. Advisory Background-Preservation Diagnostics (Never Auto-Decides)
# -----------------------------------------------------------------------------

def _scipy_ssim_map(img1: np.ndarray, img2: np.ndarray, data_range: float = 255.0) -> np.ndarray:
    """Exact Wang et al. (2004) Gaussian-window SSIM map (sigma=1.5) via SciPy."""
    x = img1.astype(np.float64)
    y = img2.astype(np.float64)
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    def _channel_ssim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        mu_a = gaussian_filter(a, sigma=1.5, truncate=3.5)
        mu_b = gaussian_filter(b, sigma=1.5, truncate=3.5)
        mu_a2 = mu_a * mu_a
        mu_b2 = mu_b * mu_b
        mu_ab = mu_a * mu_b
        sig_a2 = np.maximum(gaussian_filter(a * a, sigma=1.5, truncate=3.5) - mu_a2, 0.0)
        sig_b2 = np.maximum(gaussian_filter(b * b, sigma=1.5, truncate=3.5) - mu_b2, 0.0)
        sig_ab = gaussian_filter(a * b, sigma=1.5, truncate=3.5) - mu_ab
        num = (2.0 * mu_ab + c1) * (2.0 * sig_ab + c2)
        den = (mu_a2 + mu_b2 + c1) * (sig_a2 + sig_b2 + c2)
        return num / den

    if x.ndim == 2:
        return _channel_ssim(x, y)
    maps = [_channel_ssim(x[..., ch], y[..., ch]) for ch in range(x.shape[2])]
    return np.mean(maps, axis=0)


def compute_advisory_metrics(
    source_path: str | Path,
    mask_path: str | Path,
    generated_path: str | Path,
) -> dict[str, Any]:
    """Compute advisory background-preservation diagnostics (NOT a realism score).

    Returns:
    - ``outside_mask_ssim``: mean SSIM strictly over unmasked background pixels (mask == 0).
    - ``ssim_backend``: ``'skimage'`` if scikit-image is installed, else ``'scipy_gaussian'``.
    - ``inside_mask_mean_abs_diff``: mean |generated - source| inside mask (0..255).
    - ``outside_mask_mean_abs_diff``: mean |generated - source| outside mask (0..255).
    """
    src_arr = np.asarray(Image.open(source_path).convert("RGB"), dtype=np.float64)
    gen_arr = np.asarray(Image.open(generated_path).convert("RGB"), dtype=np.float64)
    msk_arr = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)

    inside = msk_arr >= 128
    outside = ~inside
    if not outside.any():
        raise ValueError(f"Mask has no unmasked background pixels: {mask_path}")

    try:
        from skimage.metrics import structural_similarity as skimage_ssim

        _, ssim_map = skimage_ssim(
            src_arr,
            gen_arr,
            data_range=255.0,
            channel_axis=-1,
            gaussian_weights=True,
            sigma=1.5,
            use_sample_covariance=False,
            full=True,
        )
        ssim_2d = ssim_map.mean(axis=-1) if ssim_map.ndim == 3 else ssim_map
        backend = "skimage"
    except ImportError:
        ssim_2d = _scipy_ssim_map(src_arr, gen_arr, data_range=255.0)
        backend = "scipy_gaussian"

    abs_diff = np.abs(gen_arr - src_arr).mean(axis=-1)
    outside_ssim = float(np.mean(ssim_2d[outside]))
    inside_diff = float(np.mean(abs_diff[inside])) if inside.any() else 0.0
    outside_diff = float(np.mean(abs_diff[outside]))

    return {
        "outside_mask_ssim": round(outside_ssim, 6),
        "ssim_backend": backend,
        "inside_mask_mean_abs_diff": round(inside_diff, 4),
        "outside_mask_mean_abs_diff": round(outside_diff, 4),
    }


# -----------------------------------------------------------------------------
# 3. Resumable Single-Reviewer Decision Management
# -----------------------------------------------------------------------------

def normalize_decision(raw_decision: str) -> str:
    """Normalize shorthand/case-insensitive human input into Accept, Reject, or Pending."""
    val = str(raw_decision).strip().lower()
    mapping = {
        "a": "Accept",
        "accept": "Accept",
        "accepted": "Accept",
        "r": "Reject",
        "reject": "Reject",
        "rejected": "Reject",
        "p": "Pending",
        "pending": "Pending",
    }
    if val not in mapping:
        raise ValueError(
            f"Invalid decision '{raw_decision}'. Must be one of: Accept (A), Reject (R), or Pending (P)."
        )
    return mapping[val]


def load_or_init_review_table(
    batch_df: pd.DataFrame,
    synthetic_root: Path = SYNTHETIC_DATA_DIR,
    reviewer_name: str = DEFAULT_REVIEWER_NAME,
    review_protocol: str = DEFAULT_REVIEW_PROTOCOL,
    review_csv_path: Path | None = None,
) -> tuple[pd.DataFrame, Path]:
    """Load existing ``quality_review.csv`` (preserving prior decisions) or initialize Pending rows."""
    root = Path(synthetic_root)
    review_csv = review_csv_path if review_csv_path is not None else (root / "metadata" / "quality_review.csv")

    if review_csv.is_file():
        existing_df = pd.read_csv(review_csv, keep_default_na=False)
        for col in REVIEW_COLUMNS:
            if col not in existing_df.columns:
                existing_df[col] = ""
        existing_df = existing_df[REVIEW_COLUMNS].copy()
    else:
        existing_df = pd.DataFrame(columns=REVIEW_COLUMNS)

    existing_names = set(existing_df["synthetic_image_name"].astype(str))
    new_rows: list[dict[str, Any]] = []

    for _, row in batch_df.iterrows():
        sname = str(row["synthetic_image_name"])
        if sname in existing_names:
            continue
        diag = compute_advisory_metrics(
            root / row["source_relpath"],
            root / row["mask_relpath"],
            root / row["generated_relpath"],
        )
        new_rows.append({
            "batch_id": str(row["batch_id"]),
            "synthetic_image_name": sname,
            "source_image_name": str(row["source_image_name"]),
            "mask_source_name": str(row["mask_source_name"]),
            "reviewer": reviewer_name,
            "review_protocol": review_protocol,
            "decision": "Pending",
            "reason": "",
            "review_timestamp_utc": "",
            "outside_mask_ssim": diag["outside_mask_ssim"],
            "ssim_backend": diag["ssim_backend"],
            "inside_mask_mean_abs_diff": diag["inside_mask_mean_abs_diff"],
            "outside_mask_mean_abs_diff": diag["outside_mask_mean_abs_diff"],
        })

    if new_rows:
        combined = pd.concat([existing_df, pd.DataFrame(new_rows, columns=REVIEW_COLUMNS)], ignore_index=True)
    else:
        combined = existing_df

    return combined.reset_index(drop=True), review_csv


def save_review_table(review_df: pd.DataFrame, review_csv: Path) -> Path:
    """Persist ``quality_review.csv`` atomically so pausing mid-review never corrupts state."""
    review_csv = Path(review_csv)
    review_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = review_csv.with_suffix(".csv.tmp")
    review_df[REVIEW_COLUMNS].to_csv(tmp_path, index=False)
    tmp_path.replace(review_csv)
    return review_csv


def record_review_decision(
    review_df: pd.DataFrame,
    review_csv: Path,
    *,
    synthetic_image_name: str,
    decision: str,
    reason: str = "",
    reviewer_name: str = DEFAULT_REVIEWER_NAME,
    review_protocol: str = DEFAULT_REVIEW_PROTOCOL,
) -> pd.DataFrame:
    """Record or update a single human review decision and save immediately.

    Rules:
    - ``Accept`` and ``Reject`` require a non-empty written ``reason``.
    - ``Pending`` leaves ``review_timestamp_utc`` blank and does not count as completed.
    """
    norm_decision = normalize_decision(decision)
    clean_reason = str(reason).strip()

    if norm_decision in ("Accept", "Reject") and not clean_reason:
        raise ValueError(f"A non-empty written reason is required when decision is '{norm_decision}'.")

    matches = review_df.index[review_df["synthetic_image_name"].astype(str) == str(synthetic_image_name)].tolist()
    if not matches:
        raise KeyError(f"Candidate '{synthetic_image_name}' not found in review table.")
    idx = matches[0]

    updated = review_df.copy()
    updated.at[idx, "reviewer"] = str(reviewer_name).strip()
    updated.at[idx, "review_protocol"] = str(review_protocol).strip()
    updated.at[idx, "decision"] = norm_decision
    updated.at[idx, "reason"] = clean_reason
    updated.at[idx, "review_timestamp_utc"] = (
        datetime.now(timezone.utc).isoformat() if norm_decision in ("Accept", "Reject") else ""
    )

    save_review_table(updated, review_csv)
    return updated


# -----------------------------------------------------------------------------
# 4. Side-by-Side Visualization & Resumable Interactive Review Loop
# -----------------------------------------------------------------------------

def print_review_rubric() -> None:
    """Print the Plan V2 5-point human quality-review rubric."""
    print("HUMAN QUALITY-REVIEW RUBRIC (Implementation Plan V2)")
    print("-" * 78)
    for check, accept_rule, reject_rule in HUMAN_REVIEW_RUBRIC:
        print(f"{check}")
        print(f"  Accept when: {accept_rule}")
        print(f"  Reject when: {reject_rule}")
    print("-" * 78)


def display_candidate_for_review(
    batch_row: pd.Series,
    review_row: pd.Series,
    synthetic_root: Path = SYNTHETIC_DATA_DIR,
    show_zoom_inset: bool = True,
) -> None:
    """Display Source | Binary Mask | Generated (original scale) + optional zoomed defect inset."""
    root = Path(synthetic_root)
    src_img = Image.open(root / batch_row["source_relpath"]).convert("RGB")
    msk_img = Image.open(root / batch_row["mask_relpath"]).convert("L")
    gen_img = Image.open(root / batch_row["generated_relpath"]).convert("RGB")

    ncols = 4 if show_zoom_inset else 3
    fig, axes = plt.subplots(1, ncols, figsize=(4.2 * ncols, 6.2))

    axes[0].imshow(src_img)
    axes[0].set_title(f"Clean Source (label 0)\n{batch_row['source_image_name']} ({src_img.size[0]}x{src_img.size[1]})", fontsize=9)

    axes[1].imshow(msk_img, cmap="gray")
    axes[1].set_title(
        f"Binary Mask (white=inpaint)\n{batch_row['mask_source_name']} ({float(batch_row['mask_area_ratio'])*100:.2f}%)",
        fontsize=9,
    )

    axes[2].imshow(gen_img)
    axes[2].set_title(f"Generated (original scale)\n{batch_row['synthetic_image_name']}", fontsize=9)

    if show_zoom_inset:
        msk_arr = np.asarray(msk_img, dtype=np.uint8)
        ys, xs = np.where(msk_arr >= 128)
        if len(xs) > 0:
            pad = 35
            x0 = max(0, int(xs.min()) - pad)
            y0 = max(0, int(ys.min()) - pad)
            x1 = min(gen_img.width, int(xs.max()) + 1 + pad)
            y1 = min(gen_img.height, int(ys.max()) + 1 + pad)
            zoom_crop = gen_img.crop((x0, y0, x1, y1))
            axes[3].imshow(zoom_crop)
            axes[3].set_title(f"Zoomed Mask ROI (advisory)\nbox=({x0},{y0})-({x1},{y1})", fontsize=9)
        else:
            axes[3].imshow(gen_img)
            axes[3].set_title("Mask ROI unavailable", fontsize=9)

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        f"Candidate: {batch_row['synthetic_image_name']} | Prompt: \"{batch_row['prompt']}\" | "
        f"Seed: {batch_row['seed']} | Current: {review_row['decision']}",
        fontsize=10,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.show()

    print(
        f"Advisory metrics (NOT realism): "
        f"outside_mask_ssim={float(review_row['outside_mask_ssim']):.4f} ({review_row['ssim_backend']}) | "
        f"inside_mask_diff={float(review_row['inside_mask_mean_abs_diff']):.2f} | "
        f"outside_mask_diff={float(review_row['outside_mask_mean_abs_diff']):.2f}"
    )
    if str(review_row["reason"]).strip():
        print(f"Existing decision: {review_row['decision']} | Reason: {review_row['reason']}")


def run_interactive_review(
    batch_df: pd.DataFrame,
    review_df: pd.DataFrame,
    review_csv: Path,
    *,
    synthetic_root: Path = SYNTHETIC_DATA_DIR,
    reviewer_name: str = DEFAULT_REVIEWER_NAME,
    review_protocol: str = DEFAULT_REVIEW_PROTOCOL,
    include_already_reviewed: bool = False,
    show_zoom_inset: bool = True,
) -> pd.DataFrame:
    """Resumable interactive single-reviewer loop for Jupyter/VS Code notebooks."""
    print_review_rubric()
    batch_id = str(batch_df.iloc[0]["batch_id"])
    current_df = review_df.copy()

    for pos, (_, brow) in enumerate(batch_df.iterrows(), start=1):
        sname = str(brow["synthetic_image_name"])
        rrow = current_df.loc[current_df["synthetic_image_name"] == sname].iloc[0]

        if not include_already_reviewed and str(rrow["decision"]) in ("Accept", "Reject"):
            print(f"[{pos}/{len(batch_df)}] Skipping already reviewed: {sname} ({rrow['decision']})")
            continue

        print("\n" + "=" * 78)
        print(f"Reviewing candidate {pos}/{len(batch_df)} ({batch_id}): {sname}")
        print("=" * 78)
        display_candidate_for_review(brow, rrow, synthetic_root=synthetic_root, show_zoom_inset=show_zoom_inset)

        while True:
            raw = input("Enter decision [A=Accept, R=Reject, P=Pending, Q=Pause & Quit]: ").strip()
            if raw.lower() in ("q", "quit", "exit"):
                print(f"Paused review cleanly. Progress saved in: {review_csv}")
                return current_df
            try:
                norm_dec = normalize_decision(raw)
            except ValueError as err:
                print(err)
                continue

            if norm_dec in ("Accept", "Reject"):
                reason = input(f"Written reason REQUIRED for {norm_dec}: ").strip()
                if not reason:
                    print("Reason cannot be empty for Accept or Reject. Please enter a written reason.")
                    continue
            else:
                reason = input("Optional note for Pending (press Enter to leave blank): ").strip()

            current_df = record_review_decision(
                current_df,
                review_csv,
                synthetic_image_name=sname,
                decision=norm_dec,
                reason=reason,
                reviewer_name=reviewer_name,
                review_protocol=review_protocol,
            )
            print(f"Saved: {sname} -> {norm_dec} | Reason: {reason or '(none)'}")
            break

    print("\nReached end of batch queue.")
    return current_df


# -----------------------------------------------------------------------------
# 5. Folder Sync, accepted_metadata.csv Export & Phase 4 Completion Gate
# -----------------------------------------------------------------------------

def sync_review_folders_and_exports(
    batch_id: str,
    batch_df: pd.DataFrame,
    review_df: pd.DataFrame,
    synthetic_root: Path = SYNTHETIC_DATA_DIR,
) -> dict[str, Any]:
    """Synchronize ``accepted/`` and ``rejected/`` folders and export ``accepted_metadata.csv``.

    - Non-destructive: never modifies ``generated/``, ``sources/``, ``masks/``, or
      ``generation_metadata*.csv``.
    - ``Pending`` candidates are excluded from ``accepted/``, ``rejected/``, and
      ``accepted_metadata.csv``, and do NOT count as completed reviews.
    - Phase 4 is marked complete ONLY when 0 candidates are Pending and every
      Accept/Reject decision has a non-empty written reason.
    """
    root = Path(synthetic_root)
    acc_batch_dir = root / "accepted" / batch_id
    rej_batch_dir = root / "rejected" / batch_id
    acc_batch_dir.mkdir(parents=True, exist_ok=True)
    rej_batch_dir.mkdir(parents=True, exist_ok=True)

    batch_reviews = review_df[review_df["batch_id"].astype(str) == str(batch_id)].copy()
    if set(batch_reviews["synthetic_image_name"]) != set(batch_df["synthetic_image_name"]):
        raise ValueError("Review table candidates do not match batch metadata candidates.")

    merged = batch_df.merge(
        batch_reviews[
            [
                "synthetic_image_name",
                "reviewer",
                "review_protocol",
                "decision",
                "reason",
                "review_timestamp_utc",
                "outside_mask_ssim",
                "ssim_backend",
                "inside_mask_mean_abs_diff",
                "outside_mask_mean_abs_diff",
            ]
        ],
        on="synthetic_image_name",
        how="inner",
        validate="one_to_one",
    )

    accepted_rows: list[dict[str, Any]] = []
    n_accepted = 0
    n_rejected = 0
    n_pending = 0
    missing_reasons: list[str] = []

    for _, row in merged.iterrows():
        sname = str(row["synthetic_image_name"])
        dec = str(row["decision"])
        reason = str(row["reason"]).strip()
        src_gen = root / row["generated_relpath"]
        acc_dst = acc_batch_dir / sname
        rej_dst = rej_batch_dir / sname

        if dec == "Accept":
            if not reason:
                missing_reasons.append(sname)
            shutil.copy2(src_gen, acc_dst)
            if rej_dst.exists():
                rej_dst.unlink()
            n_accepted += 1
            rec = row.to_dict()
            rec["accepted_relpath"] = f"accepted/{batch_id}/{sname}"
            rec["review_status"] = "accepted"
            accepted_rows.append(rec)
        elif dec == "Reject":
            if not reason:
                missing_reasons.append(sname)
            shutil.copy2(src_gen, rej_dst)
            if acc_dst.exists():
                acc_dst.unlink()
            n_rejected += 1
        elif dec == "Pending":
            # Strictly exclude Pending from both accepted/ and rejected/
            if acc_dst.exists():
                acc_dst.unlink()
            if rej_dst.exists():
                rej_dst.unlink()
            n_pending += 1
        else:
            raise ValueError(f"Unexpected decision '{dec}' for {sname}")

    if missing_reasons:
        raise ValueError(f"Accept/Reject decisions missing written reason: {missing_reasons}")

    # Export accepted_metadata.csv (accepted candidates ONLY; empty CSV with headers if 0 accepted)
    accepted_cols = list(merged.columns) + ["accepted_relpath"]
    accepted_df = pd.DataFrame(accepted_rows, columns=accepted_cols)
    accepted_csv = root / "metadata" / "accepted_metadata.csv"
    accepted_df.to_csv(accepted_csv, index=False)

    # Verify folder parity 1-to-1
    acc_files = sorted(p.name for p in acc_batch_dir.glob("*.png"))
    rej_files = sorted(p.name for p in rej_batch_dir.glob("*.png"))
    expected_acc = sorted(merged.loc[merged["decision"] == "Accept", "synthetic_image_name"].astype(str).tolist())
    expected_rej = sorted(merged.loc[merged["decision"] == "Reject", "synthetic_image_name"].astype(str).tolist())
    assert acc_files == expected_acc, f"accepted/ mismatch: {acc_files} vs {expected_acc}"
    assert rej_files == expected_rej, f"rejected/ mismatch: {rej_files} vs {expected_rej}"
    assert len(accepted_df) == n_accepted
    if len(accepted_df) > 0:
        assert (accepted_df["decision"] == "Accept").all()
        assert (accepted_df["source_label"].astype(int) == 0).all()
        assert (accepted_df["source_split"].astype(str).str.lower() == "train").all()
        assert (accepted_df["mask_label"].astype(int) == 1).all()

    total = len(merged)
    completed_reviews = n_accepted + n_rejected
    is_complete = (n_pending == 0) and (completed_reviews == total) and (len(missing_reasons) == 0)

    reviewers = sorted({str(r).strip() for r in merged["reviewer"] if str(r).strip()})
    protocols = sorted({str(p).strip() for p in merged["review_protocol"] if str(p).strip()})

    summary = {
        "batch_id": batch_id,
        "reviewers": reviewers,
        "review_protocol": protocols[0] if len(protocols) == 1 else protocols,
        "single_reviewer_limitation_note": (
            "Reviewed by a single human reviewer because teammate was unavailable. "
            "Documented transparently as a methodological limitation."
        ),
        "total_candidates": int(total),
        "completed_reviews": int(completed_reviews),
        "accepted_count": int(n_accepted),
        "rejected_count": int(n_rejected),
        "pending_count": int(n_pending),
        "acceptance_rate_of_completed": round(n_accepted / completed_reviews, 4) if completed_reviews > 0 else None,
        "is_phase4_complete": bool(is_complete),
        "accepted_metadata_csv": "synthetic_data/metadata/accepted_metadata.csv",
        "accepted_dir": f"synthetic_data/accepted/{batch_id}",
        "rejected_dir": f"synthetic_data/rejected/{batch_id}",
        "updated_timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }

    summary_path = root / "metadata" / "phase4_review_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
