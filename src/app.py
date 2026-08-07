"""
app.py — Gradio web interface.

Corresponds to the "Brain Tumor Severity Front End" application cell of the
notebook. It now delegates all model loading + inference to ``api.py`` so the
web UI and the programmatic/HTTP API share exactly one code path.

Prereq:
    pip install gradio
"""
import cv2
import gradio as gr
import numpy as np
from PIL import Image

from api import load_models, predict

# --- Load models once at startup -------------------------------------------
load_models()


def build_interface():
    def run(image: Image.Image):
        overlay, report, probs = predict(image)

        overlay_uint8 = (np.clip(overlay, 0, 1) * 255).astype(np.uint8)
        result = (
            f"Predicted tumor area: {report['predicted_tumor_area_pct']:.2f}%\n\n"
            f"Segmentation-based severity: {report['segmentation_severity']}\n\n"
            f"Direct classifier severity: {report['classifier_severity']} "
            f"(confidence {report['classifier_confidence'] * 100:.1f}%)\n\n"
            f"Per-class probabilities:\n"
            + "\n".join(
                f"  {n}: {p * 100:.1f}%"
                for n, p in report["per_class_probabilities"].items()
            )
        )
        return overlay_uint8, result

    return gr.Interface(
        fn=run,
        inputs=gr.Image(type="pil", label="Upload a brain MRI (FLAIR) slice"),
        outputs=[
            gr.Image(label="Tumor overlay (red = predicted tumor region)"),
            gr.Textbox(label="Severity result", lines=8),
        ],
        title="Brain Tumor Severity Classifier",
        description=(
            "Upload a single grayscale brain MRI FLAIR slice (PNG/JPG exported "
            "from a .nii volume). This is a research demo, not a diagnostic tool — "
            "do not use it for real medical decisions."
        ),
    )


if __name__ == "__main__":
    build_interface().launch(share=True)