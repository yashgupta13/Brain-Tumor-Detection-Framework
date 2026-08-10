<p align="center">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/React-20232A?style=for-the-badge&logo=react&logoColor=61DAFB" />
  <img src="https://img.shields.io/badge/Vite-646CFF?style=for-the-badge&logo=vite&logoColor=white" />
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" />
</p>

<h1 align="center">Brain Tumor Detection & Severity Classification</h1>
<p align="center">
  <b>Deep learning pipeline for MRI segmentation and clinical severity staging</b><br>
  <i>BraTS 2020 • U-Net • CNN • FastAPI • React</i>
</p>

---

## 🧠 Overview

This project provides an end-to-end system that analyzes brain MRI slices to:
1. **Segment** tumor regions using a custom **U-Net** architecture.
2. **Quantify** tumor burden as a percentage of the brain slice.
3. **Classify** clinical severity into **5 stages**: No Tumor → Mild → Moderate → Serious → Very Serious.
4. **Serve** predictions via a **FastAPI** backend and an interactive **React + Vite** frontend.

> 🔬 **Dataset:** [BraTS 2020 (MICCAI)](https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation) — 369 patients, FLAIR/T1/T1ce/T2 modalities.

---

## ✨ Features

- 🎯 **Pixel-level Segmentation** — U-Net trained with combined Dice + BCE loss.
- 📊 **Severity Staging** — 5-class CNN classifier with inverse-frequency weighting.
- 🧪 **Patient-level Splitting** — Prevents data leakage between train and validation.
- ⚡ **FastAPI Backend** — Single `POST /predict` endpoint for inference.
- 💻 **React Frontend** — Drag-and-drop MRI upload with real-time visualization.
- 🎪 **Gradio Demo** — Quick in-notebook prototyping with shareable links.

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    A[React + Vite<br/>Frontend] -->|multipart/form-data<br/>MRI Upload| B[FastAPI<br/>Backend]
    B -->|Tensor| C[U-Net<br/>Segmentation]
    C -->|Tumor Mask| D[SeverityCNN<br/>Classifier]
    D -->|Area % + Class Probs| B
    B -->|JSON Response| A
```

| Component | Technology |
|-----------|------------|
| Deep Learning | PyTorch |
| Segmentation Model | Custom U-Net (Base 32 channels) |
| Classification Model | Custom SeverityCNN (5 classes) |
| Backend API | FastAPI + Uvicorn |
| Frontend SPA | React + Vite |
| Medical I/O | NiBabel, OpenCV |
| Visualization | Matplotlib, Seaborn |

---

## 📊 Dataset

| Property | Details |
|----------|---------|
| **Source** | BraTS 2020 (Training + Validation) |
| **Patients** | 368 usable (1 excluded) |
| **Modalities** | FLAIR (primary), T1, T1ce, T2, Seg |
| **Format** | NIfTI (`.nii`) 3D volumes |
| **Slice Range** | Axial slices 60–100 |
| **Input Size** | 128 × 128 |
| **Train / Val Split** | 295 / 74 patients (patient-level) |
| **Train Slices** | 11,760 |
| **Val Slices** | 2,960 |

### Severity Labeling (Training-set Quantiles)

| Class | Criteria | Train Count | Weight |
|-------|----------|-------------|--------|
| **No Tumor** | Area ≤ 0.01% | 330 | 1.164 |
| **Mild** | ≤ 25th percentile (1.40%) | 381 | 1.008 |
| **Moderate** | ≤ 50th percentile (2.90%) | 404 | 0.950 |
| **Serious** | ≤ 75th percentile (4.68%) | 402 | 0.955 |
| **Very Serious** | > 75th percentile | 403 | 0.953 |

---

## 🎯 Results

### Segmentation (U-Net) — Validation Set

| Metric | Score |
|--------|-------|
| **Dice Coefficient** | **0.703** |
| **IoU (Jaccard)** | **0.628** |
| **Sensitivity (Recall)** | **0.847** |
| **Specificity** | **0.996** |
| **Pixel Accuracy** | **0.993** |

### Severity Classification — Validation Set

| Metric | Score |
|--------|-------|
| **Accuracy** | **0.656** |
| **Precision (macro)** | **0.665** |
| **Recall (macro)** | **0.655** |
| **F1-Score (macro)** | **0.657** |

#### Per-Class Performance

| Class | Precision | Recall |
|-------|-----------|--------|
| No Tumor | 0.79 | 0.68 |
| Mild | — | — |
| Moderate | — | — |
| Serious | — | — |
| Very Serious | — | — |

> 📎 *Attach your full accuracy report here:*  
> `![Confusion Matrix](assets/confusion_matrix.png)`  
> `![ROC Curves](assets/roc_curves.png)`

---

## 🚀 Quick Start

### 1. Clone & Setup

```bash
git clone https://github.com/yourusername/brain-tumor-severity.git
cd brain-tumor-severity
```

### 2. Backend (FastAPI)

```bash
pip install fastapi uvicorn python-multipart torch opencv-python-headless pillow numpy nibabel scikit-learn matplotlib seaborn
# Ensure model artifacts are in model_artifacts/
uvicorn fastapi_app:app --reload --port 8000
```

### 3. Frontend (React + Vite)

```bash
npm create vite@latest frontend -- --template react
cd frontend
npm install
npm run dev
```

Point the frontend API calls to `http://localhost:8000/predict`.

---

## 📁 Project Structure

```
brain-tumor-severity/
├── model_artifacts/
│   ├── unet_segmentation.pth
│   ├── severity_classifier.pth
│   └── severity_cutoffs.json
├── fastapi_app.py              # FastAPI inference server
├── frontend/                     # React + Vite SPA
│   ├── src/
│   └── ...
├── notebook/                     # Training & evaluation
│   └── brats_training.ipynb
├── outputs/
│   ├── confusion_matrix.png
│   ├── roc_curves.png
│   └── metrics_summary.txt
└── README.md
```

---

## 🔮 Future Improvements

- [ ] **Multi-modal Input** — Fuse FLAIR + T1ce + T2 instead of FLAIR-only.
- [ ] **3D Volumetric Segmentation** — Move beyond 2D slice-based inference.
- [ ] **Model Ensembling** — Boost severity classification accuracy.
- [ ] **Transformer Backbones** — Experiment with Swin-UNet or UNETR.
- [ ] **Cloud Deployment** — Host permanently on Hugging Face Spaces / AWS.

---

## ⚠️ Disclaimer

This project is for **research and educational purposes only**. It is **not** a certified medical device and should not be used for real clinical diagnosis or decision-making without proper validation, regulatory approval, and medical oversight.

---

## 📄 License

[MIT](LICENSE) © Your Name
