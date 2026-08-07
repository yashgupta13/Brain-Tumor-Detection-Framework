"""
data_loading.py — Dataset download and patient/volume discovery.

Corresponds to cells 0–2 and section [3] of the original notebook:
  * downloads the BraTS 2020 dataset via KaggleHub
  * finds the location where the per-patient `BraTS20_Training_*` folders live
  * builds the per-patient file map (FLAIR + structural scans + segmentation)

Run `download_dataset(true_path)` once to fetch the data, then use
`discover_patient_dirs()` + `get_patient_files()` for everything downstream.
"""
import glob
import os

import kagglehub

#: Per-patient file keys that the rest of the pipeline understands.
PATIENT_FILE_KEYS = ("flair", "t1", "t1ce", "t2", "seg")


def download_dataset(kaggle_id: str = "awsaf49/brats20-dataset-training-validation") -> str:
    """Download the BraTS 2020 dataset and return the extracted root path."""
    path = kagglehub.dataset_download(kaggle_id)
    print("Dataset downloaded to:", path)
    return path


def find_training_root(search_bases=None) -> str:
    """Locate the folder that directly contains the `BraTS20_Training_*` dirs.

    Searches broadly for any `*_flair.nii` file, then walks back up to the
    directory holding the patient folders.

    Args:
        search_bases: list of roots to search recursively. Defaults to the
            Kaggle input mount.
    Returns:
        Absolute path to the training-data root directory.
    Raises:
        FileNotFoundError if no FLAIR volumes are found.
    """
    if search_bases is None:
        search_bases = ["/kaggle/input"]
    for base in search_bases:
        matches = glob.glob(
            os.path.join(base, "**", "BraTS20_Training_*_flair.nii"), recursive=True
        )
        if matches:
            # matches[0] → .../MICCAI_BraTS2020_TrainingData/BraTS20_Training_001/BraTS20_Training_001_flair.nii
            patient_dir = os.path.dirname(matches[0])
            training_root = os.path.dirname(patient_dir)
            return training_root

    raise FileNotFoundError(
        "Could not find any BraTS20_Training_*_flair.nii files under "
        f"{search_bases}. Confirm the dataset is attached (check the Input panel) "
        "and re-run."
    )


def discover_patient_dirs(data_root: str):
    """Return a sorted list of patient directory paths under ``data_root``."""
    patient_dirs = sorted(glob.glob(os.path.join(data_root, "BraTS20_Training_*")))
    patient_dirs = [d for d in patient_dirs if os.path.isdir(d)]
    print(f"Found {len(patient_dirs)} patients")
    assert len(patient_dirs) > 0, "Found 0 patients — check DATA_ROOT."
    return patient_dirs


def get_patient_files(pdir: str) -> dict:
    """Map friendly keys -> absolute paths of each volume for one patient."""
    pid = os.path.basename(pdir)
    return {
        "flair": os.path.join(pdir, f"{pid}_flair.nii"),
        "t1":    os.path.join(pdir, f"{pid}_t1.nii"),
        "t1ce":  os.path.join(pdir, f"{pid}_t1ce.nii"),
        "t2":    os.path.join(pdir, f"{pid}_t2.nii"),
        "seg":   os.path.join(pdir, f"{pid}_seg.nii"),
    }


def sanity_check_first_patient(patient_dirs):
    """Print existence flags for the first patient's volumes."""
    sample = get_patient_files(patient_dirs[0])
    for k, v in sample.items():
        print(f"{k:6s} exists: {os.path.exists(v)}")
    return sample