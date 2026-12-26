from __future__ import annotations

from functools import lru_cache
import io
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image

from backend.schemas.case import CTWindowPreset

# Standard clinical Hounsfield Unit (HU) windowing presets: (Window Level, Window Width)
CT_WINDOW_PRESETS: dict[CTWindowPreset, Tuple[float, float]] = {
    "lung": (-600.0, 1500.0),
    "mediastinal": (40.0, 400.0),
    "bone": (300.0, 1500.0),
}


def apply_hu_window(hu_slice: np.ndarray, window: CTWindowPreset = "lung") -> np.ndarray:
    """Convert raw Hounsfield Unit 2D array to uint8 grayscale image for a clinical preset."""
    if window not in CT_WINDOW_PRESETS:
        raise ValueError(f"Unsupported CT window '{window}'. Expected one of {list(CT_WINDOW_PRESETS)}")
    wl, ww = CT_WINDOW_PRESETS[window]
    lower = wl - ww / 2.0
    upper = wl + ww / 2.0
    clipped = np.clip(hu_slice.astype(np.float32), lower, upper)
    normalized = (clipped - lower) / max(ww, 1.0)
    return (normalized * 255.0).astype(np.uint8)


@lru_cache(maxsize=8)
def _load_npy_cached(path_str: str, mtime_ns: int) -> np.ndarray:
    arr = np.load(path_str)
    if arr.ndim == 2:
        return arr[None, ...]
    return arr


def load_ct_volume(path: Path) -> np.ndarray:
    """
    Load a 3D CT volume in Hounsfield Units with shape (num_slices, H, W).
    Supports .npy (fast cached array), .nii/.nii.gz (nibabel), and DICOM files/dirs (pydicom/SimpleITK).
    """
    suffixes = "".join(path.suffixes).lower()
    if suffixes.endswith(".npy"):
        return _load_npy_cached(str(path.resolve()), path.stat().st_mtime_ns)

    if suffixes.endswith(".nii") or suffixes.endswith(".nii.gz"):
        import nibabel as nib

        vol = nib.load(str(path)).get_fdata()
        # Standardize to (Z, H, W)
        if vol.ndim == 3:
            return np.transpose(vol, (2, 1, 0))
        return vol

    if path.is_dir() or suffixes.endswith(".dcm"):
        import pydicom

        dcm_files = sorted(path.glob("*.dcm")) if path.is_dir() else [path]
        slices = []
        for f in dcm_files:
            ds = pydicom.dcmread(str(f))
            slope = float(getattr(ds, "RescaleSlope", 1.0))
            intercept = float(getattr(ds, "RescaleIntercept", 0.0))
            hu = ds.pixel_array.astype(np.float32) * slope + intercept
            slices.append(hu)
        return np.stack(slices, axis=0)

    # Fallback: treat PNG/JPEG as single pseudo-HU slice
    img = Image.open(path).convert("L")
    arr = np.asarray(img, dtype=np.float32)
    # Map 0..255 back into approximate -1000..400 HU range for graceful window visualization
    return (arr / 255.0 * 1400.0 - 1000.0)[None, ...]


def render_ct_slice_png(
    volume_path: Path,
    slice_index: int | None = None,
    window: CTWindowPreset = "lung",
) -> Tuple[bytes, dict]:
    """Extract a specific CT slice, apply clinical HU windowing, and return PNG bytes + metadata."""
    volume = load_ct_volume(volume_path)
    num_slices = int(volume.shape[0])
    idx = num_slices // 2 if slice_index is None else max(0, min(int(slice_index), num_slices - 1))

    hu_slice = volume[idx]
    img_u8 = apply_hu_window(hu_slice, window=window)
    pil_img = Image.fromarray(img_u8, mode="L").convert("RGB")

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    wl, ww = CT_WINDOW_PRESETS[window]

    meta = {
        "slice_index": idx,
        "num_slices": num_slices,
        "window": window,
        "window_level_hu": wl,
        "window_width_hu": ww,
        "hu_min": float(np.min(hu_slice)),
        "hu_max": float(np.max(hu_slice)),
        "height": int(img_u8.shape[0]),
        "width": int(img_u8.shape[1]),
    }
    return buf.getvalue(), meta
