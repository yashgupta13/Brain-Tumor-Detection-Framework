"""
utils.py — Preprocessing utilities.

Corresponds to section [4] of the original notebook.

Raw-intensity preprocessing only: normalize + resize, no hand-crafted feature
engineering — the network learns everything else.
"""
import cv2
import numpy as np
import nibabel as nib

from config import IMG_SIZE


def load_nii(path: str) -> np.ndarray:
    """Load a .nii volume as a numpy array of raw intensities."""
    return nib.load(path).get_fdata()


def normalize_slice(img: np.ndarray) -> np.ndarray:
    """Min-max normalize a 2D float slice to [0, 1]."""
    img = img.astype(np.float32)
    mn, mx = img.min(), img.max()
    if mx - mn < 1e-6:
        return np.zeros_like(img)
    return (img - mn) / (mx - mn)


def resize_slice(img: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """Resize an intensity slice with linear interpolation."""
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)


def resize_mask(mask: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """Resize a segmentation mask with nearest-neighbour interpolation."""
    return cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)


def tumor_area_fraction(seg_slice: np.ndarray) -> float:
    """% of the slice occupied by tumor (any of labels 1, 2, 4)."""
    tumor_pixels = np.sum(seg_slice > 0)
    total_pixels = seg_slice.size
    if total_pixels == 0:
        return 0.0
    return float(tumor_pixels) / float(total_pixels) * 100.0