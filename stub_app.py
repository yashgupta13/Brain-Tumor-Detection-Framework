"""
Mock inference backend — same API contract as fastapi_app.py, but returns
fixed/deterministic values so the frontend can be exercised end-to-end
WITHOUT the trained model weights or torch.

Endpoints mirror fastapi_app.py exactly:
    GET  /            -> status/message/device
    GET  /health      -> {"status": "healthy"}
    POST /predict     -> PredictionResponse shape

This is a dev/test stand-in (the real models are not loaded). Use for UI
round-trip testing only. Run:
    uvicorn stub_app:app --port 8000
"""
import io

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel

SEVERITY_NAMES = ["No Tumor", "Mild", "Moderate", "Serious", "Very Serious"]


class PredictionResponse(BaseModel):
    tumor_area_percent: float
    segmentation_based_severity: str
    classifier_severity: str
    classifier_confidence_percent: float
    class_probabilities: dict


app = FastAPI(
    title="Brain Tumor Severity API (STUB)",
    description="Mock inference backend matching fastapi_app.py's contract.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "status": "ok",
        "message": "Brain Tumor Severity API (STUB) is running. Mock mode.",
        "device": "mock",
    }


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)):
    if file.content_type is None or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image file (PNG/JPG).")

    try:
        contents = await file.read()
        Image.open(io.BytesIO(contents))  # parse to validate it's an image
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the uploaded image.")

    # Fixed, plausible mock values (does not depend on the image).
    probs = {"No Tumor": 2.4, "Mild": 8.7, "Moderate": 63.2, "Serious": 22.5, "Very Serious": 3.2}
    return PredictionResponse(
        tumor_area_percent=4.71,
        segmentation_based_severity="Moderate",
        classifier_severity="Moderate",
        classifier_confidence_percent=63.2,
        class_probabilities=probs,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("stub_app:app", host="0.0.0.0", port=8000, reload=True)