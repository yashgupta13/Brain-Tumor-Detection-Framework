"""
Brain Tumor Severity - FastAPI Inference Service
=================================================

Serves the two models trained in the notebook (U-Net segmentation +
SeverityCNN classifier) behind a REST API.

Expects these files to sit in the same directory as this script
(or point MODEL_DIR at wherever you downloaded them):

    unet_segmentation.pth
    severity_classifier.pth
    severity_cutoffs.json

Run locally:
    pip install fastapi uvicorn python-multipart torch torchvision opencv-python-headless pillow numpy
    uvicorn fastapi_app:app --reload --port 8000

Then open http://127.0.0.1:8000/docs for interactive Swagger UI, or POST
an image to http://127.0.0.1:8000/predict
"""

import io
import json
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# 0. Config
# ---------------------------------------------------------------------------
MODEL_DIR = os.environ.get("MODEL_DIR", ".")  # override with env var if needed
IMG_SIZE = 128
SEVERITY_NAMES = ["No Tumor", "Mild", "Moderate", "Serious", "Very Serious"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# 1. Model architectures (must match the training notebook exactly)
# ---------------------------------------------------------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1), nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class UNet(nn.Module):
    """Tumor segmentation model. Input: [B,1,H,W] -> Output: [B,1,H,W] logits."""

    def __init__(self, in_ch=1, out_ch=1, base=32):
        super().__init__()
        self.enc1 = ConvBlock(in_ch, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.enc3 = ConvBlock(base * 2, base * 4)
        self.enc4 = ConvBlock(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = ConvBlock(base * 8, base * 16)

        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
        self.dec4 = ConvBlock(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = ConvBlock(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = ConvBlock(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = ConvBlock(base * 2, base)

        self.out_conv = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return self.out_conv(d1)


class SeverityCNN(nn.Module):
    """Direct image -> severity classifier (5 classes)."""

    def __init__(self, num_classes=5):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ---------------------------------------------------------------------------
# 2. Load trained weights + severity cutoffs once, at startup
# ---------------------------------------------------------------------------
def _load_models():
    cutoffs_path = os.path.join(MODEL_DIR, "severity_cutoffs.json")
    unet_path = os.path.join(MODEL_DIR, "unet_segmentation.pth")
    cnn_path = os.path.join(MODEL_DIR, "severity_classifier.pth")

    for p in (cutoffs_path, unet_path, cnn_path):
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"Could not find '{p}'. Set MODEL_DIR env var or place model "
                f"artifacts next to fastapi_app.py."
            )

    with open(cutoffs_path) as f:
        cutoff_data = json.load(f)
    cutoffs = cutoff_data["cutoffs"]

    seg = UNet(in_ch=1, out_ch=1).to(device)
    seg.load_state_dict(torch.load(unet_path, map_location=device))
    seg.eval()

    cls = SeverityCNN(num_classes=5).to(device)
    cls.load_state_dict(torch.load(cnn_path, map_location=device))
    cls.eval()

    return seg, cls, cutoffs


seg_model, severity_model, CUTOFFS = _load_models()


def area_to_severity(area_pct: float, cutoffs=CUTOFFS) -> int:
    if area_pct <= 0.01:
        return 0
    elif area_pct <= cutoffs[0]:
        return 1
    elif area_pct <= cutoffs[1]:
        return 2
    elif area_pct <= cutoffs[2]:
        return 3
    else:
        return 4


# ---------------------------------------------------------------------------
# 3. Preprocessing (mirrors training exactly)
# ---------------------------------------------------------------------------
def preprocess(image: Image.Image):
    img = np.array(image.convert("L")).astype(np.float32)  # grayscale
    mn, mx = img.min(), img.max()
    if mx - mn < 1e-6:
        img = np.zeros_like(img)
    else:
        img = (img - mn) / (mx - mn)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float().to(device)
    return tensor


# ---------------------------------------------------------------------------
# 4. Response schema
# ---------------------------------------------------------------------------
class PredictionResponse(BaseModel):
    tumor_area_percent: float
    segmentation_based_severity: str
    classifier_severity: str
    classifier_confidence_percent: float
    class_probabilities: dict


# ---------------------------------------------------------------------------
# 5. FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Brain Tumor Severity API",
    description=(
        "Upload a grayscale brain MRI (FLAIR) slice to get a predicted tumor "
        "segmentation mask, tumor area %, and severity classification. "
        "Research demo only — not a diagnostic tool."
    ),
    version="1.0.0",
)

# Allow browser-based clients (adjust origins for production use)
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
        "message": "Brain Tumor Severity API is running. See /docs for usage.",
        "device": str(device),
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
        image = Image.open(io.BytesIO(contents))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the uploaded image.")

    tensor = preprocess(image)

    with torch.no_grad():
        # --- Segmentation branch ---
        seg_logits = seg_model(tensor)
        pred_mask = (torch.sigmoid(seg_logits) > 0.5).float().cpu().numpy()[0, 0]
        area_pct = float(pred_mask.sum()) / pred_mask.size * 100.0
        seg_severity_idx = area_to_severity(area_pct)

        # --- Classification branch ---
        cls_logits = severity_model(tensor)
        probs = torch.softmax(cls_logits, dim=1).cpu().numpy()[0]
        cls_idx = int(probs.argmax())

    return PredictionResponse(
        tumor_area_percent=round(area_pct, 2),
        segmentation_based_severity=SEVERITY_NAMES[seg_severity_idx],
        classifier_severity=SEVERITY_NAMES[cls_idx],
        classifier_confidence_percent=round(float(probs[cls_idx]) * 100.0, 1),
        class_probabilities={
            name: round(float(p) * 100.0, 1) for name, p in zip(SEVERITY_NAMES, probs)
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("fastapi_app:app", host="0.0.0.0", port=8000, reload=True)
