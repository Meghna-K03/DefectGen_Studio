# DefectGen Studio — Website Integration Guide

This guide explains how to connect the DefectGen Studio website (`app/`) to the existing Python modules, checkpoints, and saved research outputs without duplicating model logic or fabricating unavailable results.

---

## 1. Required External Files (Not Stored on GitHub)

Before running inference or inspecting images locally, place these large external artifacts into the ignored paths below (or set `DEFECTGEN_PROJECT_ROOT` / `DEFECTGEN_DATASET_ROOT`):

| Artifact | Required Local Path | Needed For |
|---|---|---|
| **Model A checkpoint** (`42.71 MB`) | `models/baseline/baseline_resnet18.pth` | Defect Classifier module (Model A) |
| **KolektorSDD2 dataset** (`~0.79 GB`) | `data/raw/KolektorSDD2/{train,test}/` | Optional training-image browsing & Phase 3 generation |
| **Generated synthetic PNGs** | `synthetic_data/{generated,sources,masks,rejected}/` | Viewing Phase 3/4 candidates in the Quality Review module |

All paths are centrally managed via [`config/paths.py`](../config/paths.py).

---

## 2. Module 1 — Defect Classifier (Model A Loading & Prediction)

Use [`src/inference_utils.py`](../src/inference_utils.py) directly so the website uses the **exact `ResizeWithPadding(224)` + ImageNet normalization** preprocessing from Model A training:

```python
from src.inference_utils import load_classifier_checkpoint, predict_single_image

# Load once on app startup (uses CUDA if available, otherwise CPU)
model_a, model_a_meta, transform_a, device = load_classifier_checkpoint()

# Predict on an uploaded PIL.Image or file path
result = predict_single_image(
    model_a,
    uploaded_image,
    transform=transform_a,
    device=device,
    class_names=model_a_meta["class_names"],
)
# Example return format:
# {
#   "predicted_class": 0,
#   "predicted_label": "Defect-free",
#   "confidence": 0.9981,
#   "probabilities": {"Defect-free": 0.9981, "Defective": 0.0019},
#   "decision_rule": "argmax(softmax(logits))"
# }
```

**Important safeguards:**
- If `models/baseline/baseline_resnet18.pth` is missing, `load_classifier_checkpoint()` raises `FileNotFoundError` — catch it and display a clear UI message instead of crashing the app.
- **Never** save user-uploaded demonstration images into `data/splits/` or any research training manifest.

---

## 3. Module 2 — SDXL Synthetic Defect Generation (Cloud / Optional)

- **Primary model:** `diffusers/stable-diffusion-xl-1.0-inpainting-0.1` (training-free inpainting).
- **Reusable utilities:** [`src/diffusion_utils.py`](../src/diffusion_utils.py) provides:
  - `assert_sdxl_gpu_ready(min_vram_gb=10.0)` — guards against launching SDXL on CPU or 6 GB local laptop GPUs (RTX 4050).
  - `load_validated_train_split()` — loads ONLY `data/splits/train.csv` (`label=0` sources, `label=1` masks; blocks val/test leakage).
  - `load_and_validate_mask(...)` — enforces white (`255`) = inpaint polarity and valid area ratio `[0.002, 0.25]`.
  - `prepare_inpaint_inputs(..., geometry_mode="diag_square_1024")` and `restore_inpaint_output(...)`.
  - `build_metadata_record(...)`, `save_generation_metadata(...)`, and `validate_batch_integrity(...)`.
- **Canonical generation workflow:** [`notebooks/03_diffusion_setup.ipynb`](../notebooks/03_diffusion_setup.ipynb) (executed on cloud GPU: Kaggle P100 / Google Colab T4 or L4).
- **Website recommendation:** Load SDXL **lazily** only if a cloud/high-VRAM GPU (`>= 10 GB`) is available. On local 6 GB laptops, catch the `RuntimeError` from `assert_sdxl_gpu_ready()` and present generation as an offline/cloud batch workflow while keeping the Classifier, Quality Review, and Dashboard modules fully functional.

---

## 4. Module 3 — Human Quality Review

Use [`src/quality_review_utils.py`](../src/quality_review_utils.py) directly:

- `load_and_validate_phase3_batch("pilot_001")` — validates provenance and file integrity.
- `load_or_init_review_table(batch_df)` — loads `synthetic_data/metadata/quality_review.csv` (resumable).
- `compute_advisory_metrics(source_path, mask_path, generated_path)` — computes advisory `outside_mask_ssim` and inside/outside pixel differences (**advisory only**, never auto-accept/reject).
- `record_review_decision(review_df, review_csv, synthetic_image_name=..., decision="Accept"|"Reject"|"Pending", reason=..., reviewer_name=...)` — enforces non-empty written reasons for `Accept`/`Reject` and persists atomically.
- `sync_review_folders_and_exports(batch_id, batch_df, review_df)` — copies `Accept` → `synthetic_data/accepted/<batch_id>/`, `Reject` → `synthetic_data/rejected/<batch_id>/`, keeps `Pending` excluded, and exports `accepted_metadata.csv` + `phase4_review_summary.json`.

Existing Stage C review records already stored in the repo:
- [`synthetic_data/metadata/quality_review.csv`](../synthetic_data/metadata/quality_review.csv) (`8` Stage C candidates: `0` accepted, `8` rejected)
- [`synthetic_data/metadata/accepted_metadata.csv`](../synthetic_data/metadata/accepted_metadata.csv) (`0` accepted rows — header only)
- [`synthetic_data/metadata/phase4_review_summary.json`](../synthetic_data/metadata/phase4_review_summary.json)

---

## 5. Module 4 — Model Comparison Dashboard (Currently Unavailable Features)

Call `get_comparison_dashboard_data()` from [`src/inference_utils.py`](../src/inference_utils.py) to read only **actual saved metrics** and availability status:

- **Available now:**
  - Model A architecture & training config (`results/baseline/model_a_config.json`)
  - Model A 19-epoch training curves (`results/baseline/training_history.csv`)
  - Model A original Colab validation & official test metrics (`results/baseline/colab_published_metrics.json`)
  - Model A local Windows validation verification (`results/baseline/local_validation_metrics.json`)
  - Phase 4 Stage C quality-review counts (`synthetic_data/metadata/phase4_review_summary.json`: `0` accepted / `8` rejected)
- **Currently UNAVAILABLE (must display `"Not available"` — do NOT use placeholder scores):**
  - Model B checkpoint inference (`models/augmented/model_b_resnet18.pth` — not trained)
  - Model B training curves and validation metrics (`results/model_b/`)
  - Model A vs. Model B side-by-side test comparison table, delta metrics, and comparison charts (`results/final/`)
