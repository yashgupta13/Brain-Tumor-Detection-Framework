"""Entrypoint exposing the Gemini FastAPI app for Vercel and uvicorn (`main:app`)."""

import sys
from pathlib import Path

BASE_DIR = str(Path(__file__).resolve().parent)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from gemini_backend import app  # noqa: E402, F401
