# DefectGen Studio — Final Research Observations

**Research Question:**
> *Does adding quality-checked synthetic defective images generated using a DIAG-inspired workflow improve industrial surface-defect classification compared with training using real images alone?*

**Final Research Outcome:** **Inconclusive.** Model B was **not trained** because **0 of 8** Stage C synthetic defective candidates passed human quality review. Following the authoritative stop condition in [`DefectGen_Studio_Updated_Implementation_Plan_v2.docx`](../../docs/DefectGen_Studio_Updated_Implementation_Plan_v2.docx), no low-realism or rejected synthetic images were used to train an augmented classifier, and no Model B metrics are fabricated.

---

## 1. Phase 1 — Dataset Preparation Summary (KolektorSDD2)

All splits were created deterministically (`random_state = 42`, stratified 80/20 split of official train) with **0 cross-split filename overlaps**, **0 exact duplicates** (SHA-256 and RGB pixel hashes), and exclusion of unpaired copy files (`10301 (copy).png`, `10301_GT (copy).png`). Source file: [`dataset_summary.json`](dataset_summary.json).

| Split | Manifest | Total | Defect-free (`0`) | Defective (`1`) | Defective % | Permitted Role |
|---|---|---:|---:|---:|---:|---|
| Training | `data/splits/train.csv` | 1,864 | 1,667 | 197 | 10.57% | Model training; Phase 3 clean sources (`0`) & defect masks (`1`) |
| Validation | `data/splits/validation.csv` | 467 | 418 | 49 | 10.49% | Model selection & early stopping only |
| Official Test | `data/splits/test.csv` | 1,004 | 894 | 110 | 10.96% | Frozen benchmark (never used for generation or tuning) |
| **Total** | — | **3,335** | **2,979** | **356** | **10.67%** | — |

---

## 2. Phase 2 — Model A Baseline Results (Real Images Only)

- **Configuration:** ImageNet-pretrained `ResNet18`, 2-class linear head, aspect-ratio-preserving `ResizeWithPadding(224, fill=(0, 0, 0))` + ImageNet normalization, `AdamW` (`lr = 1e-4`, `weight_decay = 1e-4`), `batch_size = 32`, class-weighted `CrossEntropyLoss` (`[0.5591, 4.7310]`), `seed = 42`, early stopping patience `5` on validation Macro-F1 (**best epoch = 14** of 19 run).
- **Source files:** [`../baseline/colab_published_metrics.json`](../baseline/colab_published_metrics.json), [`../baseline/local_validation_metrics.json`](../baseline/local_validation_metrics.json), [`../baseline/training_history.csv`](../baseline/training_history.csv), [`model_comparison.csv`](model_comparison.csv).

### Model A Evaluation Metrics

| Evaluation | Accuracy | Macro Precision | Macro Recall | Macro-F1 | Defective Precision | Defective Recall | Defective F1 | False Negatives |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Validation (Colab T4, Notebook 02)** | 98.07% | 97.87% | 91.72% | 94.52% | 97.62% | 83.67% | 90.11% | 8 |
| **Official Test (Colab T4, Notebook 02, frozen)** | 96.61% | 94.63% | 87.34% | 90.56% | 92.22% | 75.45% | 83.00% | 27 |
| **Validation (Local Windows verification)** | 97.64% | 96.56% | 90.58% | 93.30% | 95.24% | 81.63% | 87.91% | 9 |
| **Model B (Augmented)** | *Not trained* | *Not trained* | *Not trained* | *Not trained* | *Not trained* | *Not trained* | *Not trained* | *Not trained* |

*Note on local validation verification:* Local Windows evaluation (`Pillow 13.0.0`) differed from Colab on 2 borderline validation images (`10745.png`, `10869.png`, both near `p = 0.50`). Cross-environment Pillow `LANCZOS` ±1/255 rounding differences are documented as the strongly suspected cause.

### Model A Training Curves & Confusion Matrices (Verbatim from Notebook 02)

| Training Loss | Training Accuracy | Validation Macro-F1 |
|---|---|---|
| ![Model A Training Loss](../baseline/figures/model_a_training_loss.png) | ![Model A Training Accuracy](../baseline/figures/model_a_training_accuracy.png) | ![Model A Validation Macro-F1](../baseline/figures/model_a_val_macro_f1.png) |

| Validation Confusion Matrix (467 samples, 8 FN) | Official Test Confusion Matrix (1,004 samples, 27 FN) |
|---|---|
| ![Validation Confusion Matrix](../baseline/figures/model_a_val_confusion_matrix.png) | ![Official Test Confusion Matrix](../baseline/figures/model_a_test_confusion_matrix.png) |

Key baseline weakness: While overall official test accuracy reached **96.61%**, defective-class recall was **75.45%** (`27` missed defective samples), motivating the investigation of synthetic defective augmentation.

---

## 3. Phase 3 — Controlled DIAG-Inspired SDXL Generation

Using `diffusers/stable-diffusion-xl-1.0-inpainting-0.1` (training-free, FP16 + CPU offload, batch size `1`, strictly `train.csv` `label = 0` clean sources + `label = 1` valid training masks with area ratio `[0.002, 0.25]`):

1. **Stage A (`geom_diag_001`, 8 candidates):** Controlled geometry A/B diagnostic (`diag_square_1024` vs. `aspect_padded_1024`) on 4 fixed pairs (`seeds 52000–52003`) → selected `diag_square_1024`.
2. **Stage B (`prompt_diag_001`, 8 candidates):** Controlled prompt A/B diagnostic (`"copper metal scratches"` vs. domain-specific commutator scratch prompt) on the exact same 4 pairs and seeds → selected official DIAG prompt `"copper metal scratches"`.
3. **Stage C (`pilot_001`, 8 candidates):** Small controlled pilot on 8 fresh, unique clean training images (`seeds 60000–60007`, excluding the 4 diagnostic sources) with `diag_square_1024`, `"copper metal scratches"`, negative prompt `"smooth, plain, black, dark, shadow"`, `steps = 30`, `guidance_scale = 20.0`, `strength = 0.99`, `padding_mask_crop = 2`, `model_resolution = 1024`.

---

## 4. Phase 4 — Human Quality Review of All 8 Stage C Candidates (`pilot_001`)

All 8 Stage C candidates were manually reviewed side by side (clean source, binary mask, generated image at original scale, zoomed mask ROI) by a single human reviewer (`Rachana S`, `review_protocol = "single_reviewer"`) using the 5-point Plan V2 rubric. Structured table: [`stage_c_quality_review_summary.csv`](stage_c_quality_review_summary.csv).

- **Total reviewed:** `8 / 8` (`is_phase4_complete = true`)
- **Accepted:** **`0`** (`0.0%`)
- **Rejected:** **`8`** (`100.0%`)
- **Pending:** `0`

![Stage C Pilot Review Sheet](figures/stage_c_pilot_001_comparison.jpg)

| Candidate | Clean Source (`0`) | Mask (`1`, Area %) | Seed | Advisory Outside SSIM | Inside / Outside Diff | Decision | Reviewer Rejection Reason |
|---|---|---|---:|---:|---:|---|---|
| [`pilot_001_000.png`](stage_c_candidates/pilot_001_000.png) | `11865.png` | `11190_GT.png` (2.43%) | `60000` | 0.9900 | 59.43 / 0.78 | **Reject** | The generated defect looks artificial and overly smooth, with unnatural reflective highlights and poorly blended edges. It does not integrate realistically with the original industrial surface. |
| [`pilot_001_001.png`](stage_c_candidates/pilot_001_001.png) | `10220.png` | `11101_GT.png` (9.05%) | `60001` | 0.9903 | 25.12 / 0.81 | **Reject** | The generated defect contains repeated dark oval patterns, prominent bright outlines and an unnatural copper-coloured appearance. It does not blend convincingly with the original surface and looks more like an artificial overlay than a plausible industrial defect. |
| [`pilot_001_002.png`](stage_c_candidates/pilot_001_002.png) | `12069.png` | `10306_GT.png` (9.95%) | `60002` | 0.9888 | 30.74 / 0.77 | **Reject** | The generated defect has an unnatural copper-coloured appearance and an overly distinct shape. Its texture and edges do not blend convincingly with the original industrial surface, making it look like an artificial patch. |
| [`pilot_001_003.png`](stage_c_candidates/pilot_001_003.png) | `12134.png` | `10618_GT.png` (1.18%) | `60003` | 0.9900 | 52.51 / 0.78 | **Reject** | The generated defect appears as disconnected copper and bright-white patches with abrupt, blocky boundaries. It does not blend naturally with the surrounding metallic texture and lacks a convincing industrial scratch appearance. |
| [`pilot_001_004.png`](stage_c_candidates/pilot_001_004.png) | `11132.png` | `10678_GT.png` (1.88%) | `60004` | 0.9905 | 33.59 / 0.81 | **Reject** | The generated region resembles a circular mechanical grille with repeated vertical lines and a prominent horizontal copper strip, rather than a plausible metal surface scratch. It does not blend naturally with the original industrial texture. |
| [`pilot_001_005.png`](stage_c_candidates/pilot_001_005.png) | `10537.png` | `11962_GT.png` (1.00%) | `60005` | 0.9890 | 55.38 / 0.84 | **Reject** | The generated defect appears as an overly smooth, copper-coloured patch with an unnatural bright region. Its texture does not blend convincingly with the original rough metallic surface, making it unsuitable as a realistic industrial defect example. |
| [`pilot_001_006.png`](stage_c_candidates/pilot_001_006.png) | `11890.png` | `10090_GT.png` (0.33%) | `60006` | 0.9902 | 67.72 / 0.85 | **Reject** | The generated defect has an overly bright, uniform orange appearance with repeated vertical patterns that look artificial. It does not integrate naturally with the original metallic texture and lacks convincing industrial surface characteristics. |
| [`pilot_001_007.png`](stage_c_candidates/pilot_001_007.png) | `10480.png` | `10846_GT.png` (4.98%) | `60007` | 0.9901 | 32.32 / 0.70 | **Reject** | The generated defect has an unnaturally uniform copper-coloured appearance with repeated sharp, spike-like patterns along its boundaries. It looks like an artificial strip placed over the surface rather than a plausible industrial defect. |

---

## 5. Key Scientific Findings & Conclusion

1. **Why Model B was not trained:** Under the Plan V2 stop condition, training Model B on synthetic images that fail human realism review would test artificial overlays rather than quality-checked industrial defects. Because **0 of 8** Stage C candidates passed review, Model B was intentionally **not trained**.
2. **Inconclusive answer to the research question:** Because no acceptable synthetic defects were obtained from the training-free DIAG-inspired SDXL 1.0 Inpainting pilot, the Model A vs. Model B comparison **cannot be completed** and the overall research comparison is **inconclusive**. No claim is made that synthetic data improved industrial defect classification.
3. **Metric vs. human realism mismatch confirmed:** All 8 rejected candidates achieved very high unmasked background SSIM (`0.9888–0.9905`) and strong in-mask pixel changes (`25.12–67.72`), yet every single image failed human industrial-plausibility and texture-integration review. This empirically confirms that automated background-preservation metrics cannot replace human quality review for synthetic industrial defects.
4. **Dominant SDXL failure modes on KolektorSDD2:** Training-free SDXL 1.0 Inpainting with `"copper metal scratches"` and high guidance (`20.0`) consistently hallucinated bright orange/copper patches, repetitive geometric textures, and hard pasted-on edges rather than subtle dark-commutator micro-abrasions.
5. **Methodological limitations & future directions:**
   - Phase 4 review was performed by a single human reviewer (`Rachana S`) due to teammate unavailability.
   - Only a small controlled pilot (`8` Stage C candidates, preceded by `16` Stage A/B diagnostic candidates) was evaluated under free cloud GPU constraints.
   - Future work to overcome the generation bottleneck should explore lower guidance scales, domain-adapted fine-tuning (e.g., LoRA/DreamBooth on real defective training crops), or alternative inpainting backbones before re-attempting Model B training.
