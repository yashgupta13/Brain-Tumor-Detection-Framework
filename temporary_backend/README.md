# Temporary Gemini Backend for Brain Tumor Severity Detection

Temporary FastAPI backend using Google Gemini Vision (`google-genai`) that matches the API contract expected by the React frontend (`frontend/vite.config.js` proxies `/predict`, `/health`, `/docs`, `/openapi.json` to `http://127.0.0.1:8080`).

> Research demo only — not a diagnostic tool.

## Setup

1. Create a `.env` file (or copy `.env.example`):

   ```bash
   cp .env.example .env
   # Edit .env and set your GEMINI_API_KEY
   ```

2. Create a Python 3.12 virtual environment and install dependencies:

   ```bash
   uv venv --python 3.12 .venv
   uv pip install --python .venv/bin/python -r requirements.txt
   ```

## Run

From the repository root:

```bash
temporary_backend/.venv/bin/uvicorn gemini_backend:app --app-dir temporary_backend --reload --port 8080
```

Or from inside `temporary_backend/`:

```bash
.venv/bin/uvicorn gemini_backend:app --reload --port 8080
```

API docs: `http://127.0.0.1:8080/docs`

## Sample Images

`Dataset/` contains 3D BraTS2020 `.nii` (NIfTI) volumes, while the frontend accepts PNG/JPEG images. Two sample axial FLAIR slices extracted from `BraTS20_Training_001` are included in `sample_images/`:

- `sample_images/sample_tumor_flair.png` (slice `z=67`, ground-truth tumor area `8.76%`)
- `sample_images/sample_normal_flair.png` (slice `z=113`, ground-truth tumor area `0.00%`)

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | *(required)* | Google Gemini API key |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Primary vision model |
| `GEMINI_FALLBACK_MODELS` | `gemini-3.5-flash-lite` | Comma-separated fallback models used on HTTP 503 overload |
| `PORT` | `8080` | Port when running `python gemini_backend.py` directly |

## Run the Frontend

In another terminal:

```bash
cd frontend
npm run dev
```

Open `http://127.0.0.1:5173`. It proxies API calls directly to `http://127.0.0.1:8080`.
