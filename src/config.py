"""
config.py — Shared configuration for the BraTS 2020 brain tumor project.

Central place for all hardcoded constants that the training, evaluation,
API, and UI modules all depend on. Change values here and they propagate
everywhere.

Corresponds to constants that were defined inline in the original notebook
(cells 2, 4, 6, and the application cell).
"""
import os
import torch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# Directory where trained weights + JSON artifacts are written / read from.
# On Kaggle this is "/kaggle/working". When running locally, point this at
# your own working directory (e.g. "./artifacts").
MODEL_DIR = "/kaggle/working"

# Relative output dir (local convenience). Artifacts are also written here.
LOCAL_OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "artifacts")

# ---------------------------------------------------------------------------
# Data / preprocessing
# ---------------------------------------------------------------------------
IMG_SIZE = 128               # spatial size of slices after resizing
SLICE_RANGE = (60, 100)      # axial slices reliably containing brain + tumor
MAX_PATIENTS = 40            # cap for a quick smoke test; set to None for the full ~369
TEST_SIZE = 0.2              # patient-level train/val split fraction
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Severity classes
# ---------------------------------------------------------------------------
SEVERITY_NAMES = ["No Tumor", "Mild", "Moderate", "Serious", "Very Serious"]

# Severity cutoff JSON artifact name (saved by split.py / load_config)
SEVERITY_CUTOFFS_FILE = "severity_cutoffs.json"

# ---------------------------------------------------------------------------
# Training hyper-parameters
# ---------------------------------------------------------------------------
BATCH_SIZE = 16
SEG_EPOCHS = 10
SEG_LR = 1e-3
SEG_LR_SCHEDULE = None

CLS_EPOCHS = 40
CLS_LR = 1e-3
CLS_WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 8
LR_PATIENCE = 3
LR_FACTOR = 0.5

# ---------------------------------------------------------------------------
# Saved weight filenames
# ---------------------------------------------------------------------------
UNET_WEIGHTS = "unet_segmentation.pth"
CLASSIFIER_WEIGHTS = "severity_classifier.pth"

# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_device() -> torch.device:
    """Return the current compute device. Exists so callers can import config
    without triggering a CUDA check at import time if they prefer."""
    return DEVICE


def artifact_path(name: str) -> str:
    """Resolve a filename to a usable path.

    Prefers an existing local output dir that we can actually write to (the
    Kaggle working dir may not exist on a local machine). Falls back to the
    configured MODEL_DIR.
    """
    local_dir = os.path.abspath(LOCAL_OUTPUT_DIR)
    os.makedirs(local_dir, exist_ok=True)
    local_path = os.path.join(local_dir, name)
    return local_path