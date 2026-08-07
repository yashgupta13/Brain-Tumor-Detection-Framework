# Brain Tumor Detection & Severity Classification from MRI (BraTS 2020)

A deep learning pipeline that segments brain tumors from MRI scans and classifies their severity into 5 clinical stages, with an interactive Gradio web app for inference.

---

## 1. Overview

This project builds an end-to-end system that takes a brain MRI slice and:
1. **Segments** the tumor region using a U-Net (pixel-level mask)
2. **Estimates tumor area** as a percentage of the slice
3. **Classifies severity** into one of 5 stages (No Tumor → Mild → Moderate → Serious → Very Serious) using a CNN classifier
4. Serves predictions through a **Gradio web interface** for interactive use

The system is trained and evaluated on the **BraTS 2020** (Brain Tumor Segmentation) dataset, a benchmark MRI dataset widely used in medical imaging research.

---

## 2. Dataset

- **Source:** [BraTS20 Dataset (Kaggle)](https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation) — training/validation split of the MICCAI BraTS 2020 challenge
- **Patients:** 369 total (368 usable — 1 skipped due to missing modality files)
- **MRI Modalities used:** FLAIR (primary input), T1, T1ce, T2, and segmentation ground-truth (`seg`)
- **Format:** NIfTI (`.nii`) 3D volumes per patient
- **Slice extraction:** Axial slices in range 60–100 (the range reliably containing brain + tumor tissue)
- **Image size:** Resized to 128×128
- **Split strategy:** Split at the **patient level** (not slice level) — 295 train / 74 validation patients — to prevent data leakage between train and validation sets

| Split | Patients | Slices |
|---|---|---|
| Train | 295 | 11,760 |
| Validation | 74 | 2,960 |

---

## 3. Severity Labeling

Since BraTS provides pixel-level segmentation masks but no explicit severity label, severity classes were derived from **tumor area as a percentage of the slice**, using quantile cutoffs computed **only from the training set** (to avoid leakage):

```
Quantile cutoffs (25th / 50th / 75th percentile): [1.40%, 2.90%, 4.68%]
```

| Severity Class | Criteria |
|---|---|
| No Tumor | Tumor area ≤ 0.01% |
| Mild | Up to 25th percentile |
| Moderate | Up to 50th percentile |
| Serious | Up to 75th percentile |
| Very Serious | Above 75th percentile |

---

## 4. Methodology / Pipeline

### Step 1 — Data Preparation
- Locate the BraTS training root dynamically via glob search
- Load NIfTI volumes with `nibabel`
- Normalize intensities to [0, 1] per slice
- Resize images (bilinear) and masks (nearest-neighbor) to 128×128
- Compute tumor area fraction per slice
- Build patient-disjoint train/validation slice indices with **lazy loading** (memory-safe `Dataset`/`DataLoader`, batch size 16)
- Apply data augmentation on the training set

### Step 2 — Segmentation Model (U-Net)
- Custom **U-Net** architecture (encoder-decoder with skip connections), base channel width 32
- Input: `[B, 1, 128, 128]` FLAIR slice → Output: `[B, 1, 128, 128]` tumor mask logits
- **Loss:** Combination of Dice Loss + BCEWithLogitsLoss
- **Optimizer:** Adam, lr = 1e-3
- Trained for 10 epochs

**Training progress (loss):**
| Epoch | Train Loss | Val Loss |
|---|---|---|
| 1 | 0.556 | 0.436 |
| 2 | 0.399 | 0.458 |
| 5 | 0.365 | 0.391 |
| 6 | 0.359 | ↓ |

### Step 3 — Severity Classifier (CNN)
- Custom **SeverityCNN** (5-class classifier)
- **Class imbalance handling:** inverse-frequency class weighting computed from training labels
- **Optimizer:** AdamW, lr = 1e-3, weight_decay = 1e-4
- **Training regime:** up to 40 epochs with learning-rate scheduling and early stopping (patience = 8)

**Class distribution (training set):**
| Class | Count | Weight |
|---|---|---|
| No Tumor | 330 | 1.164 |
| Mild | 381 | 1.008 |
| Moderate | 404 | 0.950 |
| Serious | 402 | 0.955 |
| Very Serious | 403 | 0.953 |

### Step 4 — Evaluation
Comprehensive metrics computed on the held-out validation set for both models.

### Step 5 — Deployment
The trained weights (`unet_segmentation.pth`, `severity_classifier.pth`, `severity_cutoffs.json`) are exported from the notebook into a `model_artifacts/` folder and served in two ways:
- **Gradio** demo (in-notebook): quick interactive testing with a public shareable link.
- **Production API + Web App**: a **FastAPI** backend serves predictions over REST, consumed by a **React + Vite** single-page frontend where users upload an MRI slice and view the results.

---

## 5. Results

### Segmentation Performance (U-Net, validation set)

| Metric | Score |
|---|---|
| Dice Coefficient | **0.703** |
| IoU (Jaccard) | **0.628** |
| Sensitivity (Recall) | **0.847** |
| Specificity | **0.996** |
| Pixel Accuracy | **0.993** |

### Severity Classification Performance (validation set)

| Metric | Score |
|---|---|
| Accuracy | **0.656** |
| Precision (macro) | **0.665** |
| Recall (macro) | **0.655** |
| F1-score (macro) | **0.657** |

**Per-class highlights:**
- *No Tumor*: Precision 0.79 / Recall 0.68 — model is conservative in flagging "no tumor"
- Confusion matrix and per-class ROC curves (one-vs-rest, with AUC) were generated to visualize class-wise performance

### Sample Predictions

| Sample | Predicted Area | Predicted Severity | Ground Truth |
|---|---|---|---|
| 1 | 0.26% | Mild | Mild ✅ |
| 2 | 1.12% | Mild | Moderate ❌ |
| 3 | 1.92% | Moderate | Moderate ✅ |

---

## 6. Tech Stack

- **Deep Learning:** PyTorch (`torch`, `torch.nn`, `torch.nn.functional`)
- **Medical Imaging I/O:** `nibabel` (NIfTI), `opencv-python` (resizing)
- **Data Handling:** NumPy, scikit-learn (`train_test_split`, metrics)
- **Evaluation & Visualization:** `matplotlib`, `seaborn`, `scikit-learn` metrics (accuracy, precision/recall/F1, confusion matrix, ROC-AUC)
- **Backend API:** FastAPI + Uvicorn (REST endpoint serving both trained models)
- **Frontend:** React + Vite (single-page app for image upload and results display)
- **Prototyping Demo:** Gradio (in-notebook interactive testing)
- **Data Source:** `kagglehub` for dataset download
- **Hardware:** CUDA GPU (with automatic CPU fallback)

---

## 6a. System Architecture

```
┌─────────────────┐      image upload       ┌──────────────────────┐      tensor       ┌────────────────────┐
│  React + Vite    │ ──────────────────────▶ │   FastAPI backend     │ ────────────────▶ │  U-Net + SeverityCNN │
│  Frontend (SPA)   │ ◀────────────────────── │  (fastapi_app.py)     │ ◀──────────────── │  (PyTorch models)    │
└─────────────────┘   JSON prediction        └──────────────────────┘   mask + probs    └────────────────────┘
```

- **Frontend (React + Vite):** lets a user select/drag-and-drop an MRI slice, sends it to the API via `multipart/form-data`, and renders the returned tumor area %, severity label, confidence, and per-class probability breakdown.
- **Backend (FastAPI):** loads `unet_segmentation.pth`, `severity_classifier.pth`, and `severity_cutoffs.json` once at startup, exposes a `POST /predict` endpoint, and returns a JSON response. CORS is enabled so the Vite dev server (or any deployed frontend origin) can call it directly.
- **Models (PyTorch):** the same U-Net segmentation and SeverityCNN classification architectures defined and trained in the notebook, reused verbatim in the API for consistent preprocessing/inference.

---

## 7. Key Engineering Decisions

- **Patient-level train/val split** to prevent data leakage between slices of the same patient
- **Training-only quantile cutoffs** for severity binning, avoiding any use of validation data in label definition
- **Class-weighted loss** to counter class imbalance in severity categories
- **Combined Dice + BCE loss** for stable, accurate segmentation training
- **Lazy-loading `Dataset`** to keep memory usage manageable across thousands of 3D-derived slices
- **No hand-crafted features** — raw normalized intensities are fed directly to the network, letting the model learn relevant patterns

---

## 8. Outputs / Artifacts

| File | Description |
|---|---|
| `unet_segmentation.pth` | Trained U-Net segmentation model weights |
| `severity_classifier.pth` | Trained severity classification model weights |
| `severity_cutoffs.json` | Quantile cutoffs used for severity binning |
| `metrics_summary.txt` | Full segmentation + classification metrics report |
| `confusion_matrix.png` | Confusion matrix heatmap for severity classification |
| `roc_curves.png` | Per-class ROC curves (one-vs-rest) |
| `model_artifacts/` | Consolidated folder (the 3 model files above) exported for the FastAPI service |
| `fastapi_app.py` | FastAPI backend exposing `POST /predict` for inference |

### Running the full stack locally

**Backend:**
```bash
pip install fastapi uvicorn python-multipart torch opencv-python-headless pillow numpy
uvicorn fastapi_app:app --reload --port 8000
```

**Frontend (React + Vite):**
```bash
npm create vite@latest frontend -- --template react
cd frontend
npm install
npm run dev
```
Point the frontend's API calls at `http://localhost:8000/predict`.

---

## 9. Future Improvements

- Incorporate multi-modal input (FLAIR + T1ce + T2) instead of FLAIR-only for richer context
- Move from 2D slice-based segmentation to full 3D volumetric segmentation
- Improve severity classifier accuracy — potential gains from richer features, ensembling, or transformer-based backbones
- Deploy as a permanently hosted app (e.g., Hugging Face Spaces) instead of a temporary Gradio link

---

## 10. Disclaimer

This project is for **research and educational purposes only**. It is not a certified diagnostic tool and should not be used for real clinical decision-making without proper validation, regulatory approval, and medical oversight.
