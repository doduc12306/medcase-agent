#!/usr/bin/env python3
"""
Download genuine open-access thoracic CT volumes (Hounsfield Units) and Lung Adenocarcinoma
H&E histopathology tiles for Golden Cases (CASE-002 & CASE-003) — zero login required.

Sources:
  1. Thoracic CT (NIfTI raw HU + radiologist consensus nodule mask):
     TCIA LIDC-IDRI via Hugging Face (`MedOtter/LIDC-IDRI`, fallback `Kotomiya07/LIDC-IDRI`).
     Extracts 16 axial slices centered on the largest radiologist-annotated pulmonary nodule
     (for CASE-002) and 16 verified nodule-free lung-parenchyma slices (for CASE-003),
     oriented in standard radiological axial view (Anterior top, Patient Right on viewer Left).
  2. Lung Adenocarcinoma H&E Histopathology (RGB 512x512):
     LC25000 (`1aurent/LC25000`, fallback `haoling1/LC25000`, class `lung_aca`,
     Borkowski et al., arXiv:1912.12142).
"""
from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HF_ROWS_API = "https://datasets-server.huggingface.co/rows"


def _resize_hu_slice(slice_2d: np.ndarray, size: int = 256) -> np.ndarray:
    """Resize a float32 Hounsfield Unit 2D slice cleanly using bilinear interpolation."""
    pil = Image.fromarray(slice_2d.astype(np.float32), mode="F")
    resized = pil.resize((size, size), resample=Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32)


def _resize_mask_slice(mask_2d: np.ndarray, size: int = 256) -> np.ndarray:
    pil = Image.fromarray((mask_2d > 0).astype(np.uint8) * 255, mode="L")
    resized = pil.resize((size, size), resample=Image.Resampling.NEAREST)
    return (np.asarray(resized) > 127).astype(np.uint8)


def _to_radiological_axial(vol_ras_2d: np.ndarray) -> np.ndarray:
    """
    Convert canonical RAS (axis0=L->R, axis1=P->A) axial slice into standard radiological
    orientation: row 0 = Anterior (top), col 0 = Patient Right (viewer left).
    """
    return np.ascontiguousarray(vol_ras_2d[::-1, ::-1].T)


def download_real_pathology_tile(out_dir: Path) -> dict[str, Any]:
    """Download a verified real Lung Adenocarcinoma H&E tile from LC25000 via HF Datasets Server."""
    out_png = out_dir / "pathology_lung_aca.png"
    meta_path = out_dir / "pathology_meta.json"
    if out_png.exists() and meta_path.exists() and out_png.stat().st_size > 20_000:
        print(f"[CACHED] Real H&E pathology tile already present: {out_png}")
        return json.loads(meta_path.read_text(encoding="utf-8"))

    candidates = [
        ("1aurent/LC25000", "default", "train"),
        ("haoling1/LC25000", "default", "train"),
        ("Alejandro98/LC25000", "default", "train"),
    ]

    with httpx.Client(timeout=35.0, follow_redirects=True, headers={"User-Agent": "medcase-agent/0.1"}) as client:
        for dataset_id, config, split in candidates:
            try:
                # Inspect features first to identify exact integer/text label for `lung_aca`
                info_resp = client.get(
                    "https://datasets-server.huggingface.co/info",
                    params={"dataset": dataset_id, "config": config},
                )
                label_names: list[str] = []
                if info_resp.status_code == 200:
                    feats = info_resp.json().get("dataset_info", {}).get("features", {})
                    for key in ("label", "labels", "class", "category"):
                        if key in feats and isinstance(feats[key], dict) and "names" in feats[key]:
                            label_names = list(feats[key]["names"])
                            break

                target_label_idx: int | None = None
                for i, nm in enumerate(label_names):
                    if "lung_aca" in nm.lower() or ("lung" in nm.lower() and "adeno" in nm.lower()):
                        target_label_idx = i
                        break

                # Scan up to a few offsets to locate a genuine `lung_aca` image
                for offset in (0, 5000, 10000, 15000, 20000):
                    resp = client.get(
                        HF_ROWS_API,
                        params={
                            "dataset": dataset_id,
                            "config": config,
                            "split": split,
                            "offset": offset,
                            "length": 15,
                        },
                    )
                    if resp.status_code != 200:
                        break
                    rows = resp.json().get("rows", [])
                    for item in rows:
                        row = item.get("row", {})
                        lbl = row.get("label", row.get("labels", row.get("class")))
                        matched = False
                        if isinstance(lbl, str) and (
                            "lung_aca" in lbl.lower()
                            or ("lung" in lbl.lower() and "adeno" in lbl.lower())
                        ):
                            matched = True
                        elif isinstance(lbl, int) and target_label_idx is not None and lbl == target_label_idx:
                            matched = True
                        elif isinstance(lbl, int) and not label_names and lbl == 0:
                            # Fallback only if filename hints lung_aca
                            fname = str(row.get("filename") or row.get("path") or "").lower()
                            if "lungaca" in fname or "lung_aca" in fname:
                                matched = True

                        if not matched:
                            continue
                        img_field = row.get("image") or row.get("img")
                        src = img_field.get("src") if isinstance(img_field, dict) else None
                        if not src:
                            continue
                        img_resp = client.get(src)
                        img_resp.raise_for_status()
                        im = Image.open(io.BytesIO(img_resp.content)).convert("RGB")
                        im = im.resize((512, 512), resample=Image.Resampling.LANCZOS)
                        out_dir.mkdir(parents=True, exist_ok=True)
                        im.save(out_png, format="PNG")
                        meta = {
                            "source": f"LC25000 Lung Adenocarcinoma H&E (Borkowski et al., arXiv:1912.12142; mirror: {dataset_id})",
                            "dataset": dataset_id,
                            "row_idx": item.get("row_idx"),
                            "label_name": label_names[lbl] if isinstance(lbl, int) and lbl < len(label_names) else str(lbl),
                            "file": out_png.name,
                        }
                        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
                        print(f"[DONE] Saved real LC25000 lung adenocarcinoma H&E tile -> {out_png} ({dataset_id})")
                        return meta
            except Exception as exc:
                print(f"  Mirror {dataset_id} skipped ({exc})")

    raise RuntimeError("Could not download real LC25000 H&E pathology tile from Hugging Face mirrors.")


def download_real_ct_volumes(out_dir: Path, num_slices: int = 16, size: int = 256) -> dict[str, Any]:
    """
    Download 1 real LIDC-IDRI chest CT (.nii.gz, genuine Hounsfield Units) + radiologist consensus mask
    from Hugging Face (`MedOtter/LIDC-IDRI`, fallback `Kotomiya07/LIDC-IDRI`) and extract:
      - `ct_nodule.npy`: 16 axial slices centered on the peak consensus nodule slice + bbox metadata
      - `ct_normal.npy`: 16 verified nodule-free lung-parenchyma slices for the conflict showcase
    """
    nodule_npy = out_dir / "ct_nodule.npy"
    normal_npy = out_dir / "ct_normal.npy"
    meta_path = out_dir / "ct_meta.json"
    if nodule_npy.exists() and normal_npy.exists() and meta_path.exists():
        print(f"[CACHED] Real LIDC-IDRI CT volumes already present in {out_dir}")
        return json.loads(meta_path.read_text(encoding="utf-8"))

    try:
        import nibabel as nib
        from huggingface_hub import HfApi, hf_hub_download
    except ImportError as exc:
        raise RuntimeError(
            "Install medical + hub dependencies first: pip install nibabel huggingface-hub"
        ) from exc

    hf_token = (os.environ.get("HF_TOKEN") or "").strip() or None
    api = HfApi(token=hf_token)
    repos = ["MedOtter/LIDC-IDRI", "Kotomiya07/LIDC-IDRI"]
    last_err: Exception | None = None

    for repo_id in repos:
        try:
            print(f"Listing thoracic CT NIfTI files in Hugging Face dataset {repo_id}...")
            files = api.list_repo_files(repo_id=repo_id, repo_type="dataset")
            img_files = sorted(f for f in files if f.startswith("images/") and f.endswith(".nii.gz"))
            mask_set = {f for f in files if f.startswith("masks/") and f.endswith(".nii.gz")}
            pairs = [
                (img_f, "masks/" + img_f.split("/", 1)[1])
                for img_f in img_files
                if ("masks/" + img_f.split("/", 1)[1]) in mask_set
            ]
            if not pairs:
                continue

            # Inspect first few paired scans until we find one with a clear solid nodule + clean nodule-free lung slices
            for img_rel, mask_rel in pairs[:12]:
                print(f"  Downloading {img_rel} + radiologist consensus mask from {repo_id}...")
                local_img = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=img_rel, token=hf_token)
                local_mask = hf_hub_download(repo_id=repo_id, repo_type="dataset", filename=mask_rel, token=hf_token)

                nii_img = nib.as_closest_canonical(nib.load(local_img))
                nii_mask = nib.as_closest_canonical(nib.load(local_mask))
                vol = np.asarray(nii_img.dataobj, dtype=np.float32)
                mask = np.asarray(nii_mask.dataobj, dtype=np.uint8)
                if vol.ndim != 3 or mask.shape != vol.shape or vol.shape[2] < num_slices * 2:
                    continue

                # Clamp extreme non-physical HU outliers while preserving full Lung/Mediastinal/Bone HU range
                vol = np.clip(vol, -1024.0, 2000.0)
                mask_area_per_z = (mask > 0).sum(axis=(0, 1))
                best_z = int(np.argmax(mask_area_per_z))
                best_area = int(mask_area_per_z[best_z])
                if best_area < 40:
                    continue

                z_total = vol.shape[2]
                half = num_slices // 2
                # 1) Nodule sub-volume (16 slices centered at best_z -> nodule peaks at slice index 8)
                start_nod = max(0, min(z_total - num_slices, best_z - half))
                nod_indices = list(range(start_nod, start_nod + num_slices))
                nod_stack = np.stack(
                    [_resize_hu_slice(_to_radiological_axial(vol[:, :, z]), size=size) for z in nod_indices],
                    axis=0,
                )
                peak_idx_in_stack = int(best_z - start_nod)
                peak_mask_2d = _resize_mask_slice(_to_radiological_axial(mask[:, :, best_z]), size=size)
                ys, xs = np.where(peak_mask_2d > 0)
                if len(ys) == 0:
                    continue
                pad = 6
                ymin = max(0.0, (float(ys.min()) - pad) / size)
                ymax = min(1.0, (float(ys.max()) + pad) / size)
                xmin = max(0.0, (float(xs.min()) - pad) / size)
                xmax = min(1.0, (float(xs.max()) + pad) / size)

                # 2) Clean nodule-free aerated lung sub-volume for CASE-003 (clear bilateral parenchyma)
                lung_fraction = ((vol > -950.0) & (vol < -450.0)).mean(axis=(0, 1))
                best_norm_start: int | None = None
                best_lung_score = -1.0
                for s_idx in range(0, z_total - num_slices + 1):
                    window_mask = mask_area_per_z[s_idx : s_idx + num_slices]
                    # Strictly zero nodule mask voxels and separated from the nodule by >= 10 slices
                    if window_mask.sum() > 0:
                        continue
                    if abs((s_idx + half) - best_z) < 12:
                        continue
                    score = float(lung_fraction[s_idx : s_idx + num_slices].mean())
                    if score > best_lung_score:
                        best_lung_score = score
                        best_norm_start = s_idx

                if best_norm_start is None:
                    continue

                norm_indices = list(range(best_norm_start, best_norm_start + num_slices))
                norm_stack = np.stack(
                    [_resize_hu_slice(_to_radiological_axial(vol[:, :, z]), size=size) for z in norm_indices],
                    axis=0,
                )

                out_dir.mkdir(parents=True, exist_ok=True)
                np.save(nodule_npy, nod_stack.astype(np.float32))
                np.save(normal_npy, norm_stack.astype(np.float32))
                meta = {
                    "source": f"TCIA LIDC-IDRI Real Chest CT (NIfTI Hounsfield Units; mirror: {repo_id})",
                    "repo_id": repo_id,
                    "source_scan": img_rel,
                    "original_shape": list(vol.shape),
                    "nodule_default_slice": peak_idx_in_stack,
                    "nodule_slice_range": [int(nod_indices[0]), int(nod_indices[-1])],
                    "nodule_bbox": {
                        "ymin": round(ymin, 3),
                        "xmin": round(xmin, 3),
                        "ymax": round(ymax, 3),
                        "xmax": round(xmax, 3),
                    },
                    "normal_slice_range": [int(norm_indices[0]), int(norm_indices[-1])],
                    "normal_lung_fraction": round(best_lung_score, 3),
                }
                meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
                print(
                    f"[DONE] Saved real LIDC-IDRI CT volumes -> {nodule_npy.name} (nodule slice={peak_idx_in_stack}, "
                    f"bbox={meta['nodule_bbox']}) & {normal_npy.name} (clear lung frac={best_lung_score:.2f})"
                )
                return meta
        except Exception as exc:
            last_err = exc
            print(f"  CT mirror {repo_id} failed ({exc})")

    raise RuntimeError(f"Could not download real LIDC-IDRI CT volume: {last_err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download real LIDC-IDRI chest CT (HU) & LC25000 H&E pathology")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data" / "real_ct_pathology")
    parser.add_argument("--skip-ct", action="store_true")
    parser.add_argument("--skip-pathology", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if not args.skip_pathology:
        download_real_pathology_tile(args.out_dir)
    if not args.skip_ct:
        download_real_ct_volumes(args.out_dir)


if __name__ == "__main__":
    main()
