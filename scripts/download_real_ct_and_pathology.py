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


def _is_lung_aca_label(text: str) -> bool:
    s = text.strip().lower().replace("-", "_").replace(" ", "_")
    if "colon" in s:
        return False
    return ("lung_aca" in s) or ("lungaca" in s) or ("lung" in s and "adeno" in s)


def _save_pathology_result(im: Image.Image, out_dir: Path, meta: dict[str, Any]) -> dict[str, Any]:
    out_png = out_dir / "pathology_lung_aca.png"
    meta_path = out_dir / "pathology_meta.json"
    out_dir.mkdir(parents=True, exist_ok=True)
    im.convert("RGB").resize((512, 512), resample=Image.Resampling.LANCZOS).save(out_png, format="PNG")
    meta["file"] = out_png.name
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[DONE] Saved real LC25000 lung adenocarcinoma H&E tile -> {out_png} ({meta.get('dataset')})")
    return meta


def _row_is_lung_aca(
    row: dict[str, Any],
    lbl_col: str | None,
    label_names: list[str],
    organ_col: str | None,
    organ_names: list[str],
) -> tuple[bool, str]:
    """
    Verify that a dataset row is strictly Lung Adenocarcinoma (NEVER colon adenocarcinoma).
    Handles both:
      - 2-column schema (e.g. 1aurent/LC25000): organ='lung' AND label='adenocarcinomas'
      - 1-column schema (e.g. haoling1/LC25000): label='lung_aca' / 'Lung adenocarcinoma'
    """
    lbl_raw = row.get(lbl_col) if lbl_col else None
    lbl_str = (
        label_names[lbl_raw]
        if isinstance(lbl_raw, int) and 0 <= lbl_raw < len(label_names)
        else (str(lbl_raw) if lbl_raw is not None else "")
    )

    if organ_col is not None and organ_col in row:
        org_raw = row.get(organ_col)
        org_str = (
            organ_names[org_raw]
            if isinstance(org_raw, int) and 0 <= org_raw < len(organ_names)
            else str(org_raw or "")
        )
        if "lung" in org_str.lower() and "adeno" in lbl_str.lower():
            return True, f"{org_str}:{lbl_str}"
        return False, f"{org_str}:{lbl_str}"

    if _is_lung_aca_label(lbl_str):
        return True, lbl_str

    for v in row.values():
        if isinstance(v, str) and _is_lung_aca_label(v):
            return True, v
    return False, lbl_str


def download_real_pathology_tile(out_dir: Path) -> dict[str, Any]:
    """
    Download a verified real Lung Adenocarcinoma H&E tile (`lung_aca`) from LC25000
    using self-discovering HF Datasets Server (`/splits` + `/first-rows` + `/filter`).
    Supports both 2-column (`organ` + `label`, as in `1aurent/LC25000`) and 1-column (`lung_aca`) schemas.
    """
    out_png = out_dir / "pathology_lung_aca.png"
    meta_path = out_dir / "pathology_meta.json"
    if out_png.exists() and meta_path.exists() and out_png.stat().st_size > 20_000:
        print(f"[CACHED] Real H&E pathology tile already present: {out_png}")
        return json.loads(meta_path.read_text(encoding="utf-8"))

    hf_token = (os.environ.get("HF_TOKEN") or "").strip() or None
    headers = {"User-Agent": "medcase-agent/0.1"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    candidates = [
        "1aurent/LC25000",
        "haoling1/LC25000",
        "Alejandro98/LC25000",
        "ThohithReddy/LC25000",
    ]

    with httpx.Client(timeout=20.0, follow_redirects=True, headers=headers) as client:
        for dataset_id in candidates:
            try:
                sp_resp = client.get(
                    "https://datasets-server.huggingface.co/splits",
                    params={"dataset": dataset_id},
                )
                if sp_resp.status_code != 200:
                    print(f"  [SKIP] {dataset_id} /splits HTTP {sp_resp.status_code}")
                    continue
                splits = sp_resp.json().get("splits", [])
                if not splits:
                    continue

                for sp in splits[:2]:
                    config = sp.get("config", "default")
                    split = sp.get("split", "train")

                    fr_resp = client.get(
                        "https://datasets-server.huggingface.co/first-rows",
                        params={"dataset": dataset_id, "config": config, "split": split},
                    )
                    if fr_resp.status_code != 200:
                        continue
                    fr_data = fr_resp.json()
                    features = fr_data.get("features", [])

                    img_col: str | None = None
                    lbl_col: str | None = None
                    label_names: list[str] = []
                    organ_col: str | None = None
                    organ_names: list[str] = []

                    for f in features:
                        fname = f.get("name", "")
                        ftype = f.get("type", {})
                        low_n = fname.lower()
                        if isinstance(ftype, dict) and ftype.get("_type") == "Image":
                            img_col = fname
                        elif low_n == "organ":
                            organ_col = fname
                            if isinstance(ftype, dict) and "names" in ftype:
                                organ_names = list(ftype["names"])
                        elif low_n in {"label", "labels", "class", "category", "dx"} or (
                            isinstance(ftype, dict) and ftype.get("_type") == "ClassLabel" and not lbl_col
                        ):
                            lbl_col = fname
                            if isinstance(ftype, dict) and "names" in ftype:
                                label_names = list(ftype["names"])

                    img_col = img_col or "image"
                    print(
                        f"  [INFO] {dataset_id} ({config}/{split}): img={img_col}, "
                        f"organ={organ_col}({organ_names}), lbl={lbl_col}({label_names})"
                    )

                    candidate_rows: list[dict[str, Any]] = list(fr_data.get("rows", []))

                    # If not already in first-rows, jump straight via /filter
                    has_hit = any(
                        _row_is_lung_aca(it.get("row", {}), lbl_col, label_names, organ_col, organ_names)[0]
                        for it in candidate_rows
                    )
                    if not has_hit and lbl_col:
                        where_parts: list[str] = []
                        if organ_col and organ_names:
                            lung_i = next((i for i, n in enumerate(organ_names) if "lung" in n.lower()), None)
                            adeno_i = next((i for i, n in enumerate(label_names) if "adeno" in n.lower()), None)
                            if lung_i is not None and adeno_i is not None:
                                where_parts.append(f'"{organ_col}"={lung_i} AND "{lbl_col}"={adeno_i}')
                        else:
                            t_i = next((i for i, n in enumerate(label_names) if _is_lung_aca_label(n)), None)
                            if t_i is not None:
                                where_parts.append(f'"{lbl_col}"={t_i}')
                        for where in where_parts:
                            flt_resp = client.get(
                                "https://datasets-server.huggingface.co/filter",
                                params={
                                    "dataset": dataset_id,
                                    "config": config,
                                    "split": split,
                                    "where": where,
                                    "length": 5,
                                },
                            )
                            if flt_resp.status_code == 200:
                                candidate_rows = flt_resp.json().get("rows", []) + candidate_rows

                    for item in candidate_rows:
                        row = item.get("row", {})
                        matched, label_desc = _row_is_lung_aca(row, lbl_col, label_names, organ_col, organ_names)
                        if not matched:
                            continue
                        img_field = row.get(img_col) or row.get("image") or row.get("img")
                        src = img_field.get("src") if isinstance(img_field, dict) else None
                        if not src:
                            continue
                        img_resp = client.get(src)
                        img_resp.raise_for_status()
                        im = Image.open(io.BytesIO(img_resp.content))
                        return _save_pathology_result(
                            im,
                            out_dir,
                            {
                                "source": f"LC25000 Lung Adenocarcinoma H&E (Borkowski et al., arXiv:1912.12142; mirror: {dataset_id})",
                                "dataset": dataset_id,
                                "config": config,
                                "split": split,
                                "row_idx": item.get("row_idx"),
                                "label_name": label_desc,
                            },
                        )
            except Exception as exc:
                print(f"  [WARN] Mirror {dataset_id} failed ({exc})")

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
    headers = {"User-Agent": "medcase-agent/0.1"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    repos = ["MedOtter/LIDC-IDRI", "Kotomiya07/LIDC-IDRI"]
    last_err: Exception | None = None

    for repo_id in repos:
        try:
            print(f"Listing thoracic CT NIfTI files in Hugging Face dataset {repo_id}...")
            # Query ONLY images/ and masks/ subtrees (fast ~0.4s; avoids paginating 50,000+ masks_annotation files)
            with httpx.Client(timeout=20.0, follow_redirects=True, headers=headers) as client:
                r_img = client.get(f"https://huggingface.co/api/datasets/{repo_id}/tree/main/images")
                r_msk = client.get(f"https://huggingface.co/api/datasets/{repo_id}/tree/main/masks")
            if r_img.status_code != 200 or r_msk.status_code != 200:
                print(f"  [SKIP] {repo_id} tree API returned images={r_img.status_code}, masks={r_msk.status_code}")
                continue
            img_entries = [x for x in r_img.json() if str(x.get("path", "")).endswith(".nii.gz")]
            mask_set = {str(x.get("path", "")) for x in r_msk.json() if str(x.get("path", "")).endswith(".nii.gz")}
            # Sort by smallest scan first for fast reliable download
            img_entries.sort(key=lambda x: int(x.get("size") or 999_999_999))
            pairs = [
                (str(x["path"]), "masks/" + str(x["path"]).split("/", 1)[1])
                for x in img_entries
                if ("masks/" + str(x["path"]).split("/", 1)[1]) in mask_set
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
