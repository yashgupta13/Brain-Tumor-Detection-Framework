"""
Simple FastAPI backend that takes an MRI image from the frontend,
sends it to Google Gemini for a brain tumor detection analysis,
and returns/prints the result.

Run:
    pip install -r requirements.txt
    export GEMINI_API_KEY="your_key_here"
    uvicorn main:app --reload

Test:
    curl -X POST "http://127.0.0.1:8000/analyze" \
         -F "file=@/path/to/mri_image.jpg"
"""

import os
import google.generativeai as genai

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import io

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY environment variable is not set. "
        "Run: export GEMINI_API_KEY='your_key_here'"
    )

genai.configure(api_key=GEMINI_API_KEY)

# You can swap this for another vision-capable Gemini model if you like.
MODEL_NAME = "gemini-2.0-flash"
model = genai.GenerativeModel(MODEL_NAME)

PROMPT = """
You are assisting with a preliminary, non-diagnostic review of a brain MRI image.

Look at the provided MRI scan and describe:
1. Whether any region appears abnormal or suggestive of a mass/tumor.
2. Approximate location of any suspicious region (e.g., left temporal lobe).
3. Your confidence level (low / medium / high).
4. A clear disclaimer that this is NOT a medical diagnosis and a licensed
   radiologist/doctor must confirm any findings.

Respond in plain, structured text.
"""

app = FastAPI(title="Brain Tumor Detection Backend (Gemini-powered)")

# Allow the frontend (running on a different origin/port) to call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # tighten this to your frontend's URL in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/")
def root():
    return {"status": "ok", "message": "Brain tumor detection API is running."}


@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    """
    Accepts an image file (MRI scan), sends it to Gemini for analysis,
    prints the result on the server console, and returns it as JSON.
    """

    # Basic validation
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes))
    except Exception:
        raise HTTPException(status_code=400, detail="Could not read the uploaded image.")

    try:
        response = model.generate_content([PROMPT, image])
        result_text = response.text
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Gemini API error: {e}")

    # Print output on the server side
    print("\n===== Gemini Analysis Result =====")
    print(f"File: {file.filename}")
    print(result_text)
    print("===================================\n")

    return {
        "filename": file.filename,
        "analysis": result_text,
    }
