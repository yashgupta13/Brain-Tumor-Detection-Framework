"""
api.py — Model access API.

A separate, reusable interface to the trained BraTS models. This is the ONLY
module a client (CLI, web page, mobile app, or another service) needs to talk
to, instead of reaching into training internals.

Two ways to use it:

1. In-process (import + call):
   >>> from src.api import load_models, predict_image_bytes
   >>> load_models()                       # loads weights + cutoffs once
   >>> overlay, report = predict_image_bytes(open("slice.png","rb").read())

2. HTTP server (FastAPI) with `python -m src.api --serve` (or `uvicorn`):
   POST /predict   multipart/form-data  field "file" -> overlay PNG + JSON report

Dependencies: torch, numpy, cv2, Pillow; for the HTTP server add fastapi + uvicorn.
"""
import io
import json
import os

import cv2
import numpy as np
import torch
from PIL import Image

from config import (
    CLASSIFIER_WEIGHTS,
    IMG_SIZE,
    MODEL_DIR,
    SEVERITY_CUTOFFS_FILE,
    SEVERITY_NAMES,
    UNET_WEIGHTS,
    artifact_path,
)
from models import SeverityCNN, UNet


# ---------------------------------------------------------------------------
# Model registry — populated once by load_models()
# ---------------------------------------------------------------------------
_seg_model = None
_cls_model = None
_cutoffs = None
_loaded_from = None


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _resolve(name: str) -> str:
    """Find an artifact: prefer MODEL_DIR, else the local artifacts dir."""
    for cand in (os.path.join(MODEL_DIR, name), artifact_path(name)):
        if os.path.exists(cand):
            return cand
    return os.path.join(MODEL_DIR, name)  # fall back (will raise a clear error)


def load_models(model_dir: str = MODEL_DIR, device=None) -> dict:
    """Load the segmentation U-Net, severity classifier and severity cutoffs.

    Idempotent — subsequent calls are no-ops unless ``model_dir`` changes.
    Returns a dict with the loaded ``seg_model``, ``cls_model``, ``cutoffs``
    and ``device``.
    """
    global _seg_model, _cls_model, _cutoffs, _loaded_from

    if _loaded_from == model_dir and _seg_model is not None:
        return _registry()

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seg_model = UNet(in_ch=1, out_ch=1).to(device)
    seg_model.load_state_dict(torch.load(_resolve(UNET_WEIGHTS), map_location=device))
    seg_model.eval()

    cls_model = SeverityCNN(num_classes=5).to(device)
    cls_model.load_state_dict(torch.load(_resolve(CLASSIFIER_WEIGHTS), map_location=device))
    cls_model.eval()

    with open(_resolve(SEVERITY_CUTOFFS_FILE)) as f:
        _cutoffs = np.asarray(json.load(f)["cutoffs"])

    _seg_model, _cls_model, _loaded_from = seg_model, cls_model, model_dir
    print(f"Loaded models from {model_dir} on {device}.")
    return _registry()


def _registry() -> dict:
    return {
        "seg_model": _seg_model,
        "cls_model": _cls_model,
        "cutoffs": _cutoffs,
        "device": next(_seg_model.parameters()).device,
        "loaded_from": _loaded_from,
    }


def area_to_severity(area_pct, cutoffs):
    """Map a tumour-area percentage to a binned severity index (0..4).

    Equivalent to the notebook's nested if/elif chain:
        0  area <= 0.01 (no tumour)
        1  area <= cutoffs[0]
        2  area <= cutoffs[1]
        3  area <= cutoffs[2]
        4  otherwise
    """
    if area_pct <= 0.01:
        return 0
    # 1 + number of cutoffs strictly below area (= searchsorted side="left")
    return 1 + int(np.searchsorted(cutoffs, area_pct, side="left"))


# ---------------------------------------------------------------------------
# Preprocessing + inference
# ---------------------------------------------------------------------------
def preprocess_image(image: Image.Image):
    """Mirror the training-time preprocessing exactly: gray, [0,1], 128x128."""
    img = np.array(image.convert("L")).astype(np.float32)  # grayscale
    mn, mx = img.min(), img.max()
    if mx - mn < 1e-6:
        img = np.zeros_like(img)
    else:
        img = (img - mn) / (mx - mn)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    tensor = torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float().to(
        _registry()["device"])
    return tensor, img


def predict(image: Image.Image):
    """Run both models on a PIL image.

    Returns (overlay_array, report_dict, per_class_probs list).
    """
    reg = _registry()
    tensor, img_np = preprocess_image(image)

    with torch.no_grad():
        seg_logits = reg["seg_model"](tensor)
        pred_mask = (torch.sigmoid(seg_logits) > 0.5).float().cpu().numpy()[0, 0]
        area_pct = float(pred_mask.sum()) / pred_mask.size * 100.0
        seg_severity_idx = area_to_severity(area_pct, reg["cutoffs"])

        cls_logits = reg["cls_model"](tensor)
        probs = torch.softmax(cls_logits, dim=1).cpu().numpy()[0]
        cls_idx = int(probs.argmax())

    # Red overlay on the predicted tumour region
    overlay = np.stack([img_np] * 3, axis=-1)
    overlay[pred_mask > 0] = [1.0, 0.0, 0.0]

    report = {
        "predicted_tumor_area_pct": round(area_pct, 2),
        "segmentation_severity": SEVERITY_NAMES[seg_severity_idx],
        "segmentation_severity_idx": seg_severity_idx,
        "classifier_severity": SEVERITY_NAMES[cls_idx],
        "classifier_severity_idx": cls_idx,
        "classifier_confidence": round(float(probs[cls_idx]), 4),
        "per_class_probabilities": {
            name: round(float(p), 4) for name, p in zip(SEVERITY_NAMES, probs)
        },
    }
    return overlay, report, probs


def predict_image_bytes(data: bytes):
    """Convenience wrapper accepting raw image bytes (e.g. from an upload)."""
    image = Image.open(io.BytesIO(data)).convert("L")
    return predict(image)


def predict_b64(b64_string: str):
    """Convenience wrapper accepting a base64-encoded image."""
    import base64
    return predict_image_bytes(base64.b64decode(b64_string))


# ---------------------------------------------------------------------------
# (Optional) HTTP server — POST /predict
# ---------------------------------------------------------------------------
def create_app():
    """Build a FastAPI app exposing POST /predict."""
    from fastapi import FastAPI, File, UploadFile
    from fastapi.responses import JSONResponse, Response

    load_models()  # warm up on startup
    app = FastAPI(title="Brain Tumor Severity API")

    @app.get("/health")
    def health():
        return {"status": "ok", "loaded_from": _registry()["loaded_from"]}

    @app.post("/predict")
    async def predict_route(file: UploadFile = File(...)):
        data = await file.read()
        overlay, report, _ = predict_image_bytes(data)
        # Encode overlay as PNG in memory
        overlay_uint8 = (np.clip(overlay, 0, 1) * 255).astype(np.uint8)
        ok, buf = cv2.imencode(".png", cv2.cvtColor(overlay_uint8, cv2.COLOR_RGB2BGR))
        if not ok:
            return JSONResponse({"error": "overlay encoding failed"}, status_code=500)
        # Attach base64 overlay to the JSON response for simplicity
        import base64
        payload = {**report, "overlay_png_b64": base64.b64encode(buf.tobytes()).decode()}
        return JSONResponse(payload)

    return app


def main():
    """CLI: either run one-shot inference on a file or serve HTTP."""
    import sys

    load_models()
    if len(sys.argv) > 1 and sys.argv[1] == "--serve":
        import uvicorn
        uvicorn.run(create_app(), host="0.0.0.0", port=8000)
    elif len(sys.argv) > 1:
        # python -m src.api path/to/slice.png
        overlay, report, probs = predict_image_bytes(open(sys.argv[1], "rb").read())
        print(json.dumps(report, indent=2))
        out = artifact_path("prediction_overlay.png")
        cv2.imwrite(out, cv2.cvtColor((np.clip(overlay, 0, 1) * 255).astype(np.uint8),
                                      cv2.COLOR_RGB2BGR))
        print("Overlay written to", out)
    else:
        print("Usage:")
        print("  python -m src.api --serve              # start HTTP API on :8000")
        print("  python -m src.api <image.png>          # one-shot prediction to stdout")
        print("  curl  -F file=@slice.png localhost:8000/predict")


if __name__ == "__main__":
    main()