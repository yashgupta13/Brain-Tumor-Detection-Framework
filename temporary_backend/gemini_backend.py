"""
Temporary FastAPI backend powered by Google Gemini Vision.

Matches the API contract expected by the React frontend (vite.config.js proxies
/predict, /health, /docs, /openapi.json to http://127.0.0.1:8080).

Run from anywhere:
    temporary_backend/.venv/bin/uvicorn gemini_backend:app --app-dir temporary_backend --reload --port 8080
or from inside temporary_backend/:
    .venv/bin/uvicorn gemini_backend:app --reload --port 8080
"""

import io
import json
import os
import re
from pathlib import Path
from typing import Dict

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import types
from PIL import Image
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

GEMINI_API_KEY = (os.getenv("GEMINI_API_KEY") or "").strip().strip('"').strip("'")
GEMINI_MODEL = (os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite").strip()
PORT = int(os.getenv("PORT", "8080"))
FALLBACK_MODELS = [
    m.strip()
    for m in os.getenv("GEMINI_FALLBACK_MODELS", "gemini-3.5-flash-lite").split(",")
    if m.strip()
]
MAX_IMAGE_BYTES = 4 * 1024 * 1024  # 4 MB, safely under Vercel's 4.5 MB request body limit
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in (os.getenv("ALLOWED_ORIGINS") or "*").split(",")
    if origin.strip()
]

if not GEMINI_API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY environment variable is not set. "
        f"Add it to {BASE_DIR / '.env'} or export it in your shell."
    )

client = genai.Client(api_key=GEMINI_API_KEY)

# Must match SEVERITY_ORDER in frontend/src/App.jsx
SEVERITY_NAMES = ["No Tumor", "Mild", "Moderate", "Serious", "Very Serious"]

PROMPT = """
You are assisting with a preliminary, non-diagnostic research review of a grayscale brain MRI (FLAIR) slice.

Analyze the provided brain MRI image for signs of a brain tumor and estimate its severity.
Return ONLY a valid JSON object matching this exact schema:
{
  "tumor_area_percent": 5.0,
  "classifier_severity": "Mild",
  "classifier_confidence_percent": 85.5,
  "class_probabilities": {
    "No Tumor": 5.0,
    "Mild": 85.0,
    "Moderate": 8.0,
    "Serious": 1.0,
    "Very Serious": 1.0
  }
}

Rules:
- `classifier_severity` must be exactly one of: "No Tumor", "Mild", "Moderate", "Serious", "Very Serious".
- `tumor_area_percent` must be a number between 0.0 and 100.0 (use 0.0 if no tumor appears present).
- `classifier_confidence_percent` must be a number between 0.0 and 100.0.
- `class_probabilities` must include all five exact keys above, each non-negative, summing to 100.0.
- Output strict double-quoted JSON only, with no markdown fences or extra commentary.
""".strip()


# ---------------------------------------------------------------------------
# FastAPI app & schemas
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Temporary Gemini Brain Tumor Severity API",
    description=(
        "Upload a brain MRI slice image (PNG/JPEG) to get a predicted tumor "
        "severity classification using Google Gemini Vision. "
        "Research demo only — not a diagnostic tool."
    ),
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ClassProbabilities(BaseModel):
    no_tumor: float = Field(alias="No Tumor", ge=0.0, le=100.0)
    mild: float = Field(alias="Mild", ge=0.0, le=100.0)
    moderate: float = Field(alias="Moderate", ge=0.0, le=100.0)
    serious: float = Field(alias="Serious", ge=0.0, le=100.0)
    very_serious: float = Field(alias="Very Serious", ge=0.0, le=100.0)

    model_config = {"populate_by_name": True}


class GeminiPredictionSchema(BaseModel):
    tumor_area_percent: float = Field(ge=0.0, le=100.0)
    classifier_severity: str
    classifier_confidence_percent: float = Field(ge=0.0, le=100.0)
    class_probabilities: ClassProbabilities


class PredictionResponse(BaseModel):
    tumor_area_percent: float
    segmentation_based_severity: str
    classifier_severity: str
    classifier_confidence_percent: float
    class_probabilities: Dict[str, float]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _clamp(value: float, low: float = 0.0, high: float = 100.0) -> float:
    return max(low, min(high, value))


def _safe_float(value, default: float = 0.0) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if num != num:  # NaN check
        return default
    return num


def _parse_json_response(raw_text: str) -> dict:
    text = (raw_text or "").strip()
    if not text:
        raise ValueError("Gemini returned an empty response.")

    # Strip markdown code fences if present (```json ... ``` or ``` ... ```)
    fence_match = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", text, re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Fallback: extract the first JSON object found in the text
        obj_match = re.search(r"\{[\s\S]*\}", text)
        if obj_match:
            return json.loads(obj_match.group(0))
        raise


def _normalize_probabilities(raw_probs: object, fallback_severity: str) -> Dict[str, float]:
    probs: Dict[str, float] = {}
    if isinstance(raw_probs, dict):
        for name in SEVERITY_NAMES:
            probs[name] = max(0.0, _safe_float(raw_probs.get(name), 0.0))
    else:
        probs = {name: 0.0 for name in SEVERITY_NAMES}

    total = sum(probs.values())
    if total > 0.0:
        scaled = {k: (v / total) * 100.0 for k, v in probs.items()}
    else:
        scaled = {name: 0.0 for name in SEVERITY_NAMES}
        scaled[fallback_severity] = 100.0

    rounded = {name: round(scaled[name], 1) for name in SEVERITY_NAMES}
    # Fix minor rounding drift on the highest-probability class so sum == 100.0
    drift = round(100.0 - sum(rounded.values()), 1)
    if drift != 0.0:
        top_key = max(SEVERITY_NAMES, key=lambda k: rounded[k])
        rounded[top_key] = round(_clamp(rounded[top_key] + drift), 1)
    return rounded


def _normalize_severity(raw_severity: object) -> str:
    if isinstance(raw_severity, str):
        candidate = raw_severity.strip()
        for name in SEVERITY_NAMES:
            if candidate.lower() == name.lower():
                return name
    return ""


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/")
def root():
    return {
        "status": "ok",
        "message": "Gemini Brain Tumor Severity API is running. See /docs for usage.",
        "model": GEMINI_MODEL,
    }


@app.get("/health")
def health():
    return {"status": "healthy", "model": GEMINI_MODEL}


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400, detail="Please upload an image file (PNG/JPEG)."
        )

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(contents) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413, detail="Image exceeds the 4 MB size limit."
        )

    try:
        image = Image.open(io.BytesIO(contents))
        if image.mode != "RGB":
            image = image.convert("RGB")
        buffered = io.BytesIO()
        image.save(buffered, format="PNG")
        img_bytes = buffered.getvalue()
    except Exception:
        raise HTTPException(
            status_code=400, detail="Could not read the uploaded image."
        )

    models_to_try = [GEMINI_MODEL] + [m for m in FALLBACK_MODELS if m != GEMINI_MODEL]
    response = None
    used_model = GEMINI_MODEL
    last_error = None

    for candidate_model in models_to_try:
        try:
            response = await client.aio.models.generate_content(
                model=candidate_model,
                contents=[
                    types.Part.from_bytes(data=img_bytes, mime_type="image/png"),
                    PROMPT,
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=GeminiPredictionSchema,
                    temperature=0.1,
                ),
            )
            used_model = candidate_model
            break
        except Exception as e:
            last_error = e
            err_msg = str(e)
            print(f"Gemini API error with model={candidate_model}: {e}")
            # Only fall back on transient unavailability / overload
            if "503" in err_msg or "UNAVAILABLE" in err_msg:
                continue
            break

    if response is None:
        raise HTTPException(status_code=502, detail=f"Gemini API error: {last_error}")

    try:
        gemini_result = _parse_json_response(response.text)
    except Exception as e:
        print(f"Failed to parse Gemini JSON response: {e} | raw={response.text!r}")
        raise HTTPException(
            status_code=502,
            detail=f"Gemini returned an invalid JSON response: {e}",
        )

    classifier_severity = _normalize_severity(gemini_result.get("classifier_severity"))
    raw_probs = gemini_result.get("class_probabilities")
    if not classifier_severity:
        if isinstance(raw_probs, dict) and raw_probs:
            temp_probs = {
                name: max(0.0, _safe_float(raw_probs.get(name), 0.0))
                for name in SEVERITY_NAMES
            }
            if sum(temp_probs.values()) > 0:
                classifier_severity = max(SEVERITY_NAMES, key=lambda k: temp_probs[k])
        if not classifier_severity:
            classifier_severity = "No Tumor"

    class_probabilities = _normalize_probabilities(raw_probs, classifier_severity)
    tumor_area_percent = round(
        _clamp(_safe_float(gemini_result.get("tumor_area_percent"), 0.0)), 2
    )
    confidence = round(
        _clamp(
            _safe_float(
                gemini_result.get("classifier_confidence_percent"),
                class_probabilities[classifier_severity],
            )
        ),
        1,
    )

    result = PredictionResponse(
        tumor_area_percent=tumor_area_percent,
        segmentation_based_severity=classifier_severity,
        classifier_severity=classifier_severity,
        classifier_confidence_percent=confidence,
        class_probabilities=class_probabilities,
    )

    print(
        f"[predict] file={file.filename} model={used_model} "
        f"severity={result.classifier_severity} area={result.tumor_area_percent}% "
        f"conf={result.classifier_confidence_percent}%"
    )
    return result


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=PORT)
