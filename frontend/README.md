# Brain Tumor Severity — React + Vite Frontend

A minimal single-page frontend for the **FastAPI inference service**
(`../fastapi_app.py`). Upload a grayscale brain MRI (FLAIR) slice, POST it to
the backend, and view the predicted tumor area, segmentation/classifier
severity, confidence, and per-class probabilities.

## Quick start

**1. Start the backend** (from the project root where `fastapi_app.py` lives):

```bash
pip install fastapi uvicorn python-multipart torch opencv-python-headless pillow numpy
uvicorn fastapi_app:app --reload --port 8000
```

Make sure the model artifacts (`unet_segmentation.pth`,
`severity_classifier.pth`, `severity_cutoffs.json`) are next to
`fastapi_app.py`, or set the `MODEL_DIR` env var.

**2. Start the frontend dev server** (from this folder):

```bash
npm install
npm run dev
```

Open http://localhost:5173. The Vite dev proxy forwards `/predict` and
`/health` to the backend at `http://127.0.0.1:8000`, so the browser makes
same-origin requests and never hits CORS.

## How it maps to the backend

| Frontend                                | Backend endpoint (`fastapi_app.py`)        |
|-----------------------------------------|--------------------------------------------|
| `POST /predict` (multipart `file` field)| `@app.post("/predict")` → `PredictionResponse` |
| `GET /health` (health badge)            | `@app.get("/health")`                      |

The API contract is defined in `src/api.js`. The fields rendered by the UI come
from `PredictionResponse`:

- `tumor_area_percent`
- `segmentation_based_severity`
- `classifier_severity`
- `classifier_confidence_percent`
- `class_probabilities` (name → percent)

## Production build

```bash
npm run build
```

Serves `dist/`. If you deploy the API on a separate origin, set the base URL at
build time:

```bash
VITE_API_BASE=https://your-api-host.example.com npm run build
```

(Otherwise the client calls same-origin `/predict`, which is what you want when
the API and the static build are served from the same host/domain.)

## Files

```
frontend/
├── index.html          # SPA shell
├── vite.config.js      # dev proxy → backend :8000
├── package.json
└── src/
    ├── main.jsx        # React entry
    ├── App.jsx         # upload form + results panel + session history
    ├── api.js          # fetch client for /predict & /health
    └── index.css       # styling (light + dark themes)
```

## Features

- **Drag-and-drop upload** — drop an MRI anywhere on the dropzone, or
  click/`Enter` to browse. Keyboard-accessible (`role=button`, `tabIndex`).
- **Client-side validation** — rejects non-PNG/JPEG files and files over
  10 MB before any request is sent.
- **Preview** — the selected image is rendered inline with its filename.
- **Results panel** — tumor area %, segmentation & classifier severity,
  classifier confidence, and per-class probability bars color-coded by
  severity (`No Tumor`→green … `Very Serious`→red).
- **Findings are stable** — severity bars use a fixed class order, so layout
  doesn't shift with backend dict key order.
- **Session history** — each analysis is appended to a list; click an entry
  to re-open its results.
- **Backend health badge** — live `checkHealth()` probe shown in the header;
  the Analyze button is disabled while the backend is offline.
- **Dark / light themes** — follows `prefers-color-scheme` on load, with a
  manual toggle in the header.
- **Loading & error states** — animated spinner while running inference;
  backend `detail` messages are surfaced to the user; transport failures are
  reported distinctly.

## Notes

- Research demo only — **not a diagnostic tool** (mirrors the backend's own
  disclaimer).
- No image overlay/mask is shown because the backend returns only text metrics
  (it does not return a segmented mask image in the response).
- The API contract is unchanged from `fastapi_app.py`; `api.js` only adds
  clearer error classification (client validation vs HTTP status vs network
  failure).