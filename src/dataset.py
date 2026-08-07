"""
dataset.py — Memory-safe PyTorch Dataset for 2D brain-tumor slices.

Corresponds to section [5-FIXED] of the original notebook where the
`BraTSDatasetAugmented` class is defined.

Design notes (kept intentionally from the notebook):
  * NO `_cache` dict — the previous cached version blew up memory on ~369
    patients. This version reads only the single requested axial slice from
    disk on every `__getitem__` call.
  * Augmentation (flip / 90-degree rotation) is applied optionally at load
    time and mirrors the exact same transforms used in training.
"""
import random

import numpy as np
import torch
from torch.utils.data import Dataset

from config import IMG_SIZE
from data_loading import get_patient_files
from utils import normalize_slice, resize_mask, resize_slice


class BraTSDatasetAugmented(Dataset):
    """Lazy, memory-safe dataset over a list of slice records.

    Each record is a dict like::

        {
            "patient_dir": "/.../BraTS20_Training_001",
            "slice_idx":   60,
            "area_pct":    7.42,     # assigned during index building
            "severity":    2,        # assigned during split/severity step
        }
    """

    def __init__(self, records, img_size: int = IMG_SIZE, augment: bool = False):
        self.records = records
        self.img_size = img_size
        self.augment = augment

    def _load_slice(self, pdir: str, key: str, slice_idx: int) -> np.ndarray:
        files = get_patient_files(pdir)
        img = nib_load_slice(files[key], slice_idx)
        return img

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        s = rec["slice_idx"]

        flair_slice = self._load_slice(rec["patient_dir"], "flair", s)
        seg_slice = self._load_slice(rec["patient_dir"], "seg", s)

        flair_slice = normalize_slice(flair_slice)
        flair_slice = resize_slice(flair_slice, self.img_size)
        seg_binary = (seg_slice > 0).astype(np.float32)
        seg_binary = resize_mask(seg_binary, self.img_size)

        if self.augment:
            if random.random() > 0.5:  # horizontal flip
                flair_slice = np.fliplr(flair_slice).copy()
                seg_binary = np.fliplr(seg_binary).copy()
            if random.random() > 0.5:  # vertical flip
                flair_slice = np.flipud(flair_slice).copy()
                seg_binary = np.flipud(seg_binary).copy()
            k = random.choice([0, 1, 2, 3])  # random 90-degree rotation
            if k > 0:
                flair_slice = np.rot90(flair_slice, k).copy()
                seg_binary = np.rot90(seg_binary, k).copy()

        img_t = torch.from_numpy(flair_slice.astype(np.float32)).unsqueeze(0).float()
        mask_t = torch.from_numpy(seg_binary).unsqueeze(0).float()
        label_t = torch.tensor(rec["severity"], dtype=torch.long)

        return img_t, mask_t, label_t


def nib_load_slice(path: str, slice_idx: int):
    """Read exactly one 2D axial slice from a .nii volume.

    Uses `nibabel`'s lazy dataobj so we never load the whole 3D volume into
    memory — only the requested slice is realised.
    """
    import nibabel
    img = nibabel.load(path)
    return np.asarray(img.dataobj[:, :, slice_idx])