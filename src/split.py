"""
split.py — Patient-level split, slice index building, and severity binning.

Corresponds to sections [5-FIXED], [6-FIXED] and [7-FIXED] of the notebook.

Key correctness guarantees preserved from the notebook:
  * Patients are split FIRST (not slices), so no patient's slices appear in
    both train and validation.
  * Severity quantile cutoffs are computed from TRAINING slices only — using
    validation data to define the bins would itself be subtle leakage.
  * Datasets/loaders are built from the pre-split, patient-disjoint indices.

NOTE: the notebook calls `build_slice_index(...)` but never defines it. That
helper is reconstructed here because the whole pipeline depends on it: it walks
every patient's axial slices in SLICE_RANGE, reads the ground-truth mask, and
emits a per-slice record with the tumour area fraction.
"""
import json

import numpy as np
from sklearn.model_selection import train_test_split as sk_split
from torch.utils.data import DataLoader

from config import (
    BATCH_SIZE,
    MAX_PATIENTS,
    RANDOM_STATE,
    SLICE_RANGE,
    TEST_SIZE,
    artifact_path,
)
from data_loading import get_patient_files
from dataset import BraTSDatasetAugmented
from utils import load_nii, tumor_area_fraction

# NOTE: `random` is intentionally not needed in this module anymore — the
# DataLoader handles shuffling. slice_index building iterates deterministically.


def build_slice_index(patient_dirs, max_patients=None, slice_range=SLICE_RANGE):
    """Build a list of per-slice records across all patients in ``patient_dirs``.

    Args:
        patient_dirs: list of patient folder paths (patient-disjoint already
            if you split patients before calling this).
        max_patients: optional cap for a quick smoke test.
        slice_range: (start, end) axial-slice bounds to include.

    Returns:
        List of dicts: {"patient_dir", "slice_idx", "area_pct"}.
    """
    if max_patients is not None:
        patient_dirs = list(patient_dirs)[:max_patients]

    records = []
    lo, hi = slice_range
    for pdir in patient_dirs:
        files = get_patient_files(pdir)
        seg = load_nii(files["seg"])  # full 3D mask for this patient
        n_slices = seg.shape[2]
        for s in range(lo, min(hi, n_slices)):
            area_pct = tumor_area_fraction(seg[:, :, s])
            records.append({
                "patient_dir": pdir,
                "slice_idx": s,
                "area_pct": area_pct,
            })
    return records


def split_patients(patient_dirs, test_size=TEST_SIZE, random_state=RANDOM_STATE,
                   max_patients=MAX_PATIENTS):
    """Split patients (not slices) into train / validation lists."""
    subset = list(patient_dirs) if max_patients is None else list(patient_dirs)[:max_patients]
    train_patients, val_patients = sk_split(
        subset, test_size=test_size, random_state=random_state
    )
    print(f"Train patients: {len(train_patients)} | Val patients: {len(val_patients)}")
    return train_patients, val_patients


def build_splits(patient_dirs, max_patients=MAX_PATIENTS):
    """One-shot: split patients, build slice indices + area stats per split."""
    train_patients, val_patients = split_patients(patient_dirs, max_patients=max_patients)

    train_slice_index = build_slice_index(train_patients, max_patients=None)
    val_slice_index = build_slice_index(val_patients, max_patients=None)

    print("Train slices:", len(train_slice_index))
    print("Val slices:", len(val_slice_index))

    train_areas = np.array([r["area_pct"] for r in train_slice_index])
    if len(train_areas):
        print("Train area%% stats -> min: %.2f max: %.2f mean: %.2f"
              % (train_areas.min(), train_areas.max(), train_areas.mean()))

    return train_slice_index, val_slice_index, train_areas


# ---------------------------------------------------------------------------
# Severity binning
# ---------------------------------------------------------------------------
def compute_severity_cutoffs(train_areas):
    """Quantile cutoffs from TRAINING slices only (nonzero areas)."""
    nonzero = train_areas[train_areas > 0]
    q = np.quantile(nonzero, [0.25, 0.50, 0.75])
    print("Quantile cutoffs (from training patients only):", q)
    return q


def area_to_severity(area_pct, cutoffs):
    """Map a tumour-area percentage to a binned severity index (0..4)."""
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


def assign_severities(train_slice_index, val_slice_index, cutoffs):
    """Attach a `severity` field to every record in both indices."""
    from config import SEVERITY_NAMES

    for r in train_slice_index:
        r["severity"] = area_to_severity(r["area_pct"], cutoffs)
    for r in val_slice_index:
        r["severity"] = area_to_severity(r["area_pct"], cutoffs)

    train_sev_counts = np.bincount([r["severity"] for r in train_slice_index], minlength=5)
    val_sev_counts = np.bincount([r["severity"] for r in val_slice_index], minlength=5)
    print("\nTrain severity distribution:")
    for name, c in zip(SEVERITY_NAMES, train_sev_counts):
        print(f"  {name}: {c}")
    print("Val severity distribution:")
    for name, c in zip(SEVERITY_NAMES, val_sev_counts):
        print(f"  {name}: {c}")
    return train_sev_counts, val_sev_counts


def save_severity_cutoffs(cutoffs, path=None):
    """Persist cutoffs + names so the API/UI can reload them later."""
    from config import SEVERITY_CUTOFFS_FILE, SEVERITY_NAMES

    path = path or artifact_path(SEVERITY_CUTOFFS_FILE)
    with open(path, "w") as f:
        json.dump({"cutoffs": cutoffs.tolist(), "names": SEVERITY_NAMES}, f)
    print("Saved", path)
    return path


def load_severity_cutoffs(path=None):
    """Load previously saved cutoffs + names."""
    from config import SEVERITY_CUTOFFS_FILE

    path = path or artifact_path(SEVERITY_CUTOFFS_FILE)
    with open(path) as f:
        data = json.load(f)
    return np.asarray(data["cutoffs"]), data["names"]


# ---------------------------------------------------------------------------
# Datasets / loaders
# ---------------------------------------------------------------------------
def make_loaders(train_slice_index, val_slice_index, batch_size=BATCH_SIZE,
                 num_workers=0, train_augment=True):
    """Build train/val datasets and DataLoaders from pre-split indices."""
    train_ds = BraTSDatasetAugmented(train_slice_index, augment=train_augment)
    val_ds = BraTSDatasetAugmented(val_slice_index, augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size,
                            shuffle=False, num_workers=num_workers)

    print("Train batches:", len(train_loader), "| Val batches:", len(val_loader))
    return train_ds, val_ds, train_loader, val_loader