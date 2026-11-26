# DefectGen Studio

**Research Question:**
> *Does adding quality-checked synthetic defective images generated using a DIAG-inspired workflow improve industrial surface-defect classification compared with training using real images alone?*

---

## 1. Project Objective

DefectGen Studio investigates whether a training-free, DIAG-inspired latent diffusion inpainting workflow (**SDXL 1.0 Inpainting**) can generate realistic industrial surface defects on clean commutator images, pass strict human quality review, and improve binary surface-defect classification (`0 = Defect-free`, `1 = Defective`) over a real-image-only **ResNet18** baseline (**Model A**).

- **Task:** Image-level binary classification (`0 = Defect-free`, `1 = Defective`). This project does **not** perform pixel-level segmentation or anomaly localisation.
- **Authoritative Implementation Plan:** [`docs/DefectGen_Studio_Updated_Implementation_Plan_v2.docx`](docs/DefectGen_Studio_Updated_Implementation_Plan_v2.docx) (Version 2.0).

---

## 2. Dataset Information (KolektorSDD2)

The project uses the public **KolektorSDD2** industrial surface-defect dataset (`train/` and `test/` PNG images with binary `_GT.png` masks). Unpaired duplicate files (`10301 (copy).png`, `10301_GT (copy).png`) are excluded.

| Split | Manifest (Tracked) | Total | Defect-free (`0`) | Defective (`1`) | Permitted Use |
|---|---|---:|---:|---:|---|
| Training | `data/splits/train.csv` | 1,864 | 1,667 (89.43%) | 197 (10.57%) | Classifier training; Phase 3 clean sources (`0`) & defect mask templates (`1`) |
| Validation | `data/splits/validation.csv` | 467 | 418 (89.51%) | 49 (10.49%) | Model selection & early stopping only; **never** generation |
| Official Test | `data/splits/test.csv` | 1,004 | 894 (89.04%) | 110 (10.96%) | **Frozen** for final comparison only; **never** generation or tuning |
| **Total** | — | **3,335** | **2,979** | **356** | 0 cross-split overlaps; 0 exact duplicates (SHA-256 & RGB pixel hash) |

---

## 3. Model A — Pretrained ResNet18 Baseline (Completed)

- **Notebook (preserved record):** `notebooks/02_baseline_classifier.ipynb`
- **Reusable inference code:** `src/inference_utils.py`
- **Configuration:** ImageNet-pretrained `ResNet18`, 2-class linear head, aspect-ratio-preserving `ResizeWithPadding(224, fill=(0, 0, 0))` with `LANCZOS` + ImageNet normalization, `AdamW` (`lr=1e-4`, `weight_decay=1e-4`), `batch_size=32`, class-weighted `CrossEntropyLoss` (`[0.5591, 4.7310]`), `seed=42`, max 20 epochs, early stopping patience 5 on validation Macro-F1 (**best epoch = 14**).

### Model A Published Results (Google Colab, Tesla T4)
Saved verbatim in [`results/baseline/colab_published_metrics.json`](results/baseline/colab_published_metrics.json) (official test set remains frozen):

| Split | Accuracy | Macro-F1 | Defective Precision | Defective Recall | Defective F1 | False Negatives |
|---|---:|---:|---:|---:|---:|---:|
| Validation (467) | 98.07% | 94.52% | 97.62% | 83.67% | 90.11% | 8 |
| Official Test (1,004) | 96.61% | 90.56% | 92.22% | 75.45% | 83.00% | 27 |

### Model A Local Windows Validation Verification (`validation.csv` only)
Saved separately in [`results/baseline/local_validation_metrics.json`](results/baseline/local_validation_metrics.json) (Windows, Python 3.12.10, PyTorch 2.14.1, Pillow 13.0.0; CPU and RTX 4050 CUDA gave identical results):

| Split | Accuracy | Macro-F1 | Defective Precision | Defective Recall | Defective F1 | False Negatives |
|---|---:|---:|---:|---:|---:|---:|
| Validation (467) | 97.64% | 93.30% | 95.24% | 81.63% | 87.91% | 9 |

*Discrepancy note:* Checkpoint authenticity is confirmed (`best_epoch=14`, `best_validation_macro_f1=0.9452113722576356`, `num_batches_tracked=826`). Local Windows validation differed from Colab on 2 borderline samples (`10745.png` and `10869.png`, both near `p=0.50`). Cross-environment Pillow `LANCZOS` ±1/255 rounding differences are documented as the strongly suspected cause (not conclusively proven). Any future Model A vs. Model B comparison must evaluate both checkpoints in the exact same runtime with identical preprocessing.

---

## 4. Synthetic Defect Generation — Pretrained SDXL Inpainting (Executed)

- **Model:** `diffusers/stable-diffusion-xl-1.0-inpainting-0.1` (training-free inpainting, FP16 + CPU offload + VAE slicing/tiling, batch size 1, executed on Google Colab GPU).
- **Notebook & module:** `notebooks/03_diffusion_setup.ipynb`, `src/diffusion_utils.py`.
- **Data protocol:** Strictly training-only (`label=0` clean sources paired with `label=1` training defect masks filtered to area ratio `[0.002, 0.25]`; `183` valid masks retained).
- **Executed batches (metadata tracked in `synthetic_data/metadata/`):**
  1. **Stage A (`geom_diag_001`, 8 candidates):** Controlled geometry comparison (`diag_square_1024` vs. `aspect_padded_1024`) on 4 fixed pairs (`seeds 52000–52003`) → selected `diag_square_1024`.
  2. **Stage B (`prompt_diag_001`, 8 candidates):** Controlled prompt comparison (`"copper metal scratches"` vs. domain-specific commutator prompt) on the exact same 4 pairs & seeds → selected official DIAG prompt `"copper metal scratches"`.
  3. **Stage C (`pilot_001`, 8 candidates):** Small controlled pilot on 8 fresh, unique clean training images (`seeds 60000–60007`, excluding the 4 diagnostic sources) with `diag_square_1024`, `"copper metal scratches"`, negative prompt `"smooth, plain, black, dark, shadow"`, `steps=30`, `guidance_scale=20.0`, `strength=0.99`, `padding_mask_crop=2`, `model_resolution=1024`.

---

## 5. Human Quality-Review Process (Completed for Stage C `pilot_001`)

- **Notebook & module:** `notebooks/05_quality_evaluation.ipynb`, `src/quality_review_utils.py`.
- **Protocol:** Single human reviewer (`Rachana S`, `review_protocol = "single_reviewer"`) using the 5-point Plan V2 rubric (defect visibility, industrial plausibility, texture integration, mask alignment, background preservation). Unmasked-region SSIM (`0.9888–0.9905`) and pixel differences were used strictly as advisory background-preservation diagnostics, never as realism scores.
- **Actual Stage C (`pilot_001`) Review Results** (recorded in [`synthetic_data/metadata/quality_review.csv`](synthetic_data/metadata/quality_review.csv) and [`synthetic_data/metadata/phase4_review_summary.json`](synthetic_data/metadata/phase4_review_summary.json)):
  - **Total candidates reviewed:** `8 / 8` (`is_phase4_complete = true`)
  - **Accepted synthetic images:** **`0`** (`accepted_metadata.csv` has `0` rows)
  - **Rejected synthetic images:** **`8`** (primary failure modes: artificial/overly smooth copper-coloured patches, blocky/unblended edges, repeated geometric patterns, and poor texture integration with the dark rough commutator surface)
  - **Pending:** `0`

In accordance with the Implementation Plan V2 **stop condition**, Model B was **not** trained on rejected or low-realism synthetic images. The overall research comparison is therefore **inconclusive** — there is currently **no evidence** from this pipeline that SDXL-generated synthetic defects improved classification performance.

**Organized Final Research Artifacts:**
- Final research observations & all 8 candidates with rejection reasons: [`results/final/research_observations.md`](results/final/research_observations.md)
- Model comparison summary (Model A actual metrics; Model B = *Not trained*): [`results/final/model_comparison.csv`](results/final/model_comparison.csv)
- Stage C 8-candidate review table: [`results/final/stage_c_quality_review_summary.csv`](results/final/stage_c_quality_review_summary.csv)
- Actual Stage C candidate images & contact sheet: `results/final/stage_c_candidates/` and [`results/final/figures/stage_c_pilot_001_comparison.jpg`](results/final/figures/stage_c_pilot_001_comparison.jpg)
- Dataset split summary: [`results/final/dataset_summary.json`](results/final/dataset_summary.json)
- Model A training curves & confusion matrices: `results/baseline/figures/`

---

## 6. Current Project Status

| Phase | Scope | Status |
|---|---|---|
| **Phase 0** | Scaffolding, path portability, `.gitignore`, Model A preservation | **Completed** |
| **Phase 1** | KolektorSDD2 dataset preparation & leakage-free splits | **Completed** |
| **Phase 2** | Model A (`ResNet18`) real-image baseline | **Completed** |
| **Phase 3** | Controlled DIAG-inspired SDXL 1.0 Inpainting (Stages A, B, C) | **Completed (pilot)** |
| **Phase 4** | Human quality review of Stage C (`pilot_001`, 8 candidates) | **Completed (`0` accepted / `8` rejected)** |
| **Phase 5** | Model B augmented classifier training | **NOT started** (blocked by `0` accepted images) |
| **Phase 6** | Model A vs. Model B official test comparison | **Inconclusive / NOT completed** (Model B not trained) |
| **Phase 7** | Website integration (`app/`) | **Ready for teammate integration (Model A + Review + Status)** |

---

## 7. Project Folder Structure

```text
DefectGen_Studio/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   ├── __init__.py
│   └── paths.py                             # Portable PROJECT_ROOT & DATASET_ROOT configuration
├── src/
│   ├── __init__.py
│   ├── inference_utils.py                   # Model A loading, ResizeWithPadding(224), prediction, dashboard status
│   ├── diffusion_utils.py                   # Phase 3 train-only safeguards, mask checks, SDXL geometry & metadata
│   └── quality_review_utils.py              # Phase 4 resumable review, advisory SSIM, folder sync & exports
├── docs/
│   ├── DefectGen_Studio_Updated_Implementation_Plan_v2.docx
│   └── WEBSITE_INTEGRATION_GUIDE.md         # Teammate guide for connecting the website
├── data/
│   ├── raw/KolektorSDD2/                    # Excluded from Git — place downloaded dataset here
│   └── splits/                              # Tracked CSV manifests (train.csv, validation.csv, test.csv)
├── notebooks/
│   ├── 01_dataset_exploration.ipynb         # Preserved Phase 1 Colab record
│   ├── 02_baseline_classifier.ipynb         # Preserved Phase 2 Model A Colab record
│   ├── 03_diffusion_setup.ipynb             # Portable Phase 3 SDXL setup & Stages A/B/C notebook
│   └── 05_quality_evaluation.ipynb          # Phase 4 human quality-review notebook (embedded PNGs stripped)
├── experiments/
│   └── archive/phase3_legacy/               # Preserved legacy exploratory notebooks
├── synthetic_data/                          # PNGs excluded from Git; metadata CSVs/JSONs tracked
│   ├── generated/                           # (ignored)
│   ├── sources/                             # (ignored)
│   ├── masks/                               # (ignored)
│   ├── accepted/                            # (ignored — currently 0 images)
│   ├── rejected/                            # (ignored — 8 Stage C images locally)
│   ├── pilot_reports/                       # (ignored)
│   └── metadata/                            # Tracked generation & review CSVs/JSONs
├── models/                                  # Checkpoints excluded from Git
│   ├── baseline/                            # Place baseline_resnet18.pth here
│   └── augmented/                           # Empty (Model B not trained)
├── results/
│   ├── baseline/                            # Tracked Model A config, history, metrics & Notebook 02 figures
│   ├── model_b/                             # Empty (Model B not trained)
│   └── final/                               # Final observations, comparison CSV, Stage C 8 candidates & review summary
└── app/                                     # Reserved for website integration
```

---

## 8. Installation Instructions

```bash
git clone https://github.com/Meghna-K03/DefectGen_Studio.git
cd DefectGen_Studio

# Recommended: create and activate a Python 3.11/3.12 virtual environment
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

# Install PyTorch/torchvision matching your CUDA or CPU setup (https://pytorch.org/get-started/locally/)
# Then install project dependencies:
pip install -r requirements.txt
```

---

## 9. External Dataset and Checkpoint Setup

Large binaries and images are intentionally excluded from GitHub via `.gitignore`. To run locally or integrate the website:

1. **KolektorSDD2 dataset (~0.79 GB):** Download from the official KolektorSDD2 source and extract `train/` and `test/` into `data/raw/KolektorSDD2/` (or set environment variable `DEFECTGEN_DATASET_ROOT`).
2. **Model A checkpoint (42.71 MB):** Obtain `baseline_resnet18.pth` from shared team storage (Google Drive) and place it at `models/baseline/baseline_resnet18.pth`.
3. **Synthetic pilot PNGs (optional for inspecting rejected Stage C images):** Download from shared team Google Drive into `synthetic_data/{generated,sources,masks,rejected,pilot_reports}/`.
4. **Custom paths:** Override defaults anywhere via `DEFECTGEN_PROJECT_ROOT` and `DEFECTGEN_DATASET_ROOT` (handled by `config/paths.py`).

---

## 10. Running the Notebooks & Website Integration

- **Phase 1 & 2 (`notebooks/01_dataset_exploration.ipynb`, `02_baseline_classifier.ipynb`):** Preserved historical Google Colab records; do not re-run to alter splits or retrain Model A.
- **Phase 3 (`notebooks/03_diffusion_setup.ipynb`):** Designed for cloud GPUs (**Kaggle P100 16 GB** or **Google Colab T4/L4**). Blocks execution on `< 10 GB` VRAM GPUs (such as local 6 GB laptops).
- **Phase 4 (`notebooks/05_quality_evaluation.ipynb`):** Runs locally on CPU for single-reviewer resumable visual inspection.
- **Website Integration (`app/`):** See **[`docs/WEBSITE_INTEGRATION_GUIDE.md`](docs/WEBSITE_INTEGRATION_GUIDE.md)** for exact code examples covering Model A loading, single-image defect prediction, optional SDXL calls, quality-review helpers, and explicit handling of unavailable Model B comparison features.

---

## 11. Known Limitations

1. **Zero accepted synthetic images in Stage C:** All 8 `pilot_001` candidates generated by training-free SDXL 1.0 Inpainting failed human realism review due to artificial copper-coloured patches, sharp/blocky boundaries, and poor texture integration — even though unmasked background SSIM was high (`0.9888–0.9905`).
2. **Model B not trained / comparison incomplete:** Because 0 candidates passed quality review, Model B has not been trained and no Model A vs. Model B test comparison exists.
3. **Single human reviewer in Phase 4:** Stage C review was performed by one team member (`Rachana S`) because the second reviewer was unavailable.
4. **Compute constraint:** SDXL 1.0 Inpainting requires cloud GPU VRAM (`>= 10 GB`) and cannot run reliably on a local 6 GB laptop GPU.
5. **Cross-environment preprocessing sensitivity:** Model A validation showed a 2-image borderline difference between Colab Linux and local Windows (`Pillow 13.0.0`), strongly suspected to stem from `LANCZOS` ±1/255 rounding differences.
6. **Historical Phase 1/2 notebooks:** `01_dataset_exploration.ipynb` and `02_baseline_classifier.ipynb` retain their original Colab `/content` paths as preserved historical records; all Phase 3+ scripts and notebooks use portable `config/paths.py`.
