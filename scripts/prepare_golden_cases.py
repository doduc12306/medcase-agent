#!/usr/bin/env python3
"""
Prepare the 3 Golden Cases (CASE-001, CASE-002, CASE-003) in data/cases/.

Each case contains 6 indexed studies in metadata (including non-essential distractor studies)
so selective retrieval savings are genuinely measured.
Generates realistic synthetic medical phantom images + real 3D Hounsfield Unit CT volumes (.npy)
immediately out of the box, and optionally merges real NIH Open-i PNGs when available.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _make_cxr_phantom(
    out_path: Path,
    view: str = "PA",
    lesion: str | None = None,
    seed: int = 42,
) -> None:
    """Create a realistic 512x512 grayscale chest radiograph phantom with ribs, lungs, heart, and optional lesion."""
    rng = np.random.default_rng(seed)
    h, w = 512, 512
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    img = np.full((h, w), 36.0, dtype=np.float32)

    if view == "PA":
        # Thoracic cage silhouette
        torso = (((xx - 256) / 195) ** 2 + ((yy - 275) / 215) ** 2) <= 1.0
        img[torso] = 112.0

        # Left and right aerated lung fields (darker radiolucent regions)
        r_lung = (((xx - 178) / 76) ** 2 + ((yy - 252) / 145) ** 2) <= 1.0
        l_lung = (((xx - 336) / 74) ** 2 + ((yy - 246) / 140) ** 2) <= 1.0
        img[r_lung | l_lung] = 44.0

        # Spine & mediastinum + cardiac shadow
        spine = np.abs(xx - 256) < 22
        heart = (((xx - 282) / 56) ** 2 + ((yy - 315) / 68) ** 2) <= 1.0
        img[spine & torso] = 158.0
        img[heart] = 152.0

        # Curved rib arcs across lung fields
        for ry in range(135, 375, 28):
            arc = np.abs((yy - ry) - 0.0014 * ((xx - 256) ** 2)) < 4.0
            img[arc & (r_lung | l_lung)] += 22.0

        # Optional focal clinical finding
        if lesion == "rll_consolidation":
            # Right lower lobe airspace opacity (radiographic left = patient right)
            op = np.exp(-(((xx - 176) ** 2) / (2 * 28**2) + ((yy - 332) ** 2) / (2 * 24**2)))
            img += op * 88.0
        elif lesion == "rul_nodule":
            # Suspicious right upper/mid solid pulmonary nodule
            nod = np.exp(-(((xx - 168) ** 2) / (2 * 13**2) + ((yy - 208) ** 2) / (2 * 13**2)))
            img += nod * 105.0
        elif lesion == "superimposition_artifact":
            # Faint pseudo-opacity over rib/soft tissue crossing in right lower zone
            art = np.exp(-(((xx - 190) ** 2) / (2 * 26**2) + ((yy - 338) ** 2) / (2 * 18**2)))
            img += art * 64.0
    else:
        # Lateral chest radiograph geometry
        torso = (((xx - 256) / 150) ** 2 + ((yy - 270) / 215) ** 2) <= 1.0
        img[torso] = 110.0
        lung = (((xx - 246) / 96) ** 2 + ((yy - 255) / 145) ** 2) <= 1.0
        img[lung] = 46.0
        spine = (xx > 318) & (xx < 362) & torso
        img[spine] = 166.0
        heart = (((xx - 198) / 48) ** 2 + ((yy - 315) / 56) ** 2) <= 1.0
        img[heart] = 148.0
        if lesion == "rll_consolidation":
            # Posterior inferior retrocardiac / lower lobe opacity on lateral view
            op = np.exp(-(((xx - 286) ** 2) / (2 * 25**2) + ((yy - 332) ** 2) / (2 * 22**2)))
            img += op * 86.0

    # Subtle quantum mottle noise
    img += rng.normal(0.0, 4.2, size=(h, w))
    img_u8 = np.clip(img, 0, 255).astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img_u8, mode="L").save(out_path)


def _make_ct_hu_volume(out_path: Path, has_nodule: bool = False, seed: int = 101) -> None:
    """
    Create a genuine 3D Hounsfield Unit CT volume (16 slices x 256 x 256, float32)
    so Lung (WL -600/WW 1500), Mediastinal (WL 40/WW 400), and Bone (WL 300/WW 1500)
    windowing behave realistically like clinical DICOM/NIfTI CT scans.
    """
    rng = np.random.default_rng(seed)
    z_slices, h, w = 16, 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    vol = np.full((z_slices, h, w), -1000.0, dtype=np.float32)  # Ambient air (-1000 HU)
    body = (((xx - 128) / 104) ** 2 + ((yy - 128) / 82) ** 2) <= 1.0
    r_lung = (((xx - 86) / 36) ** 2 + ((yy - 126) / 46) ** 2) <= 1.0
    l_lung = (((xx - 170) / 36) ** 2 + ((yy - 126) / 46) ** 2) <= 1.0
    mediastinum = (((xx - 128) / 26) ** 2 + ((yy - 118) / 30) ** 2) <= 1.0
    spine = (((xx - 128) / 14) ** 2 + ((yy - 176) / 13) ** 2) <= 1.0
    rib_ring = ((((xx - 128) / 94) ** 2 + ((yy - 128) / 72) ** 2) >= 0.88) & (
        (((xx - 128) / 98) ** 2 + ((yy - 128) / 76) ** 2) <= 1.02
    )

    for z in range(z_slices):
        sl = vol[z]
        sl[body] = 40.0  # Soft tissue (+40 HU)
        sl[r_lung | l_lung] = -760.0  # Aerated lung parenchyma (-760 HU)
        sl[mediastinum] = 52.0  # Mediastinal vessels/soft tissue (+52 HU)
        sl[spine] = 720.0  # Vertebral cortical bone (+720 HU)
        sl[rib_ring] = 580.0  # Ribs (+580 HU)

        # Spiculated solid pulmonary nodule in right upper/mid lung around slices 6..10
        if has_nodule and 6 <= z <= 10:
            z_scale = 1.0 - abs(z - 8) * 0.22
            dist = np.sqrt((xx - 80) ** 2 + (yy - 114) ** 2)
            nodule_mask = dist <= (11.5 * z_scale)
            sl[nodule_mask] = 35.0  # Solid soft-tissue nodule (+35 HU)
            # Mild spiculation spikes
            spic = (dist <= (16.5 * z_scale)) & (np.abs(np.sin(5 * np.arctan2(yy - 114, xx - 80))) > 0.82)
            sl[spic] = -210.0

        sl += rng.normal(0.0, 14.0, size=(h, w))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, vol)


def _make_pathology_patch(out_path: Path, seed: int = 202) -> None:
    """Create a realistic 512x512 H&E histopathology tile (pink eosin stroma + purple atypical glands)."""
    rng = np.random.default_rng(seed)
    h, w = 512, 512
    # Eosinophilic pink background
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[..., 0] = 228.0
    base[..., 1] = 178.0
    base[..., 2] = 205.0
    base += rng.normal(0.0, 9.0, size=(h, w, 3))

    img = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    # Atypical glandular acini + hyperchromatic nuclei clusters (hematoxylin purple)
    for _ in range(42):
        cx = int(rng.integers(32, w - 32))
        cy = int(rng.integers(32, h - 32))
        rx = int(rng.integers(14, 34))
        ry = int(rng.integers(12, 30))
        draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=(244, 224, 236), outline=(112, 52, 138), width=4)
        for _n in range(12):
            nx = cx + int(rng.integers(-rx, rx))
            ny = cy + int(rng.integers(-ry, ry))
            draw.ellipse((nx - 3, ny - 3, nx + 3, ny + 3), fill=(72, 24, 108))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def _make_distractor_image(out_path: Path, label: str) -> None:
    """Simple placeholder for unrequested distractor studies (never opened by selective agent)."""
    img = Image.new("L", (256, 256), color=28)
    draw = ImageDraw.Draw(img)
    draw.rectangle((16, 16, 240, 240), outline=140, width=2)
    draw.text((28, 118), label, fill=190)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def _pick_openi_cases(openi_dir: Path | None) -> dict[str, Path]:
    """Select real downloaded Open-i cases by category tag for swapping into Golden Cases."""
    picked: dict[str, Path] = {}
    if not openi_dir or not openi_dir.exists():
        return picked
    for meta_file in sorted(openi_dir.glob("*/openi_meta.json")):
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        case_dir = meta_file.parent
        tag = meta.get("category_tag", "other")
        has_pa = (case_dir / "pa.png").exists()
        has_lat = (case_dir / "lateral.png").exists()
        if not has_pa:
            continue
        if tag == "opacity" and has_lat and "opacity_paired" not in picked:
            picked["opacity_paired"] = case_dir
        elif tag == "opacity" and "opacity_pa" not in picked and case_dir != picked.get("opacity_paired"):
            picked["opacity_pa"] = case_dir
        elif tag == "nodule" and "nodule_pa" not in picked:
            picked["nodule_pa"] = case_dir
        elif tag == "normal" and has_lat and "normal_paired" not in picked:
            picked["normal_paired"] = case_dir
        elif tag == "normal" and "normal_pa" not in picked and case_dir != picked.get("normal_paired"):
            picked["normal_pa"] = case_dir
    return picked


def prepare_all(
    cases_dir: Path,
    openi_dir: Path | None = None,
    real_assets_dir: Path | None = None,
) -> list[str]:
    import shutil

    cases_dir.mkdir(parents=True, exist_ok=True)
    picked = _pick_openi_cases(openi_dir)
    using_real_openi = bool(picked)

    # Check for real LIDC-IDRI CT (HU) & LC25000 H&E pathology assets
    if real_assets_dir is None:
        default_real = PROJECT_ROOT / "data" / "real_ct_pathology"
        if default_real.exists():
            real_assets_dir = default_real

    real_ct_nod = (real_assets_dir / "ct_nodule.npy") if real_assets_dir else None
    real_ct_norm = (real_assets_dir / "ct_normal.npy") if real_assets_dir else None
    real_patho = (real_assets_dir / "pathology_lung_aca.png") if real_assets_dir else None
    has_real_ct = bool(real_ct_nod and real_ct_nod.exists() and real_ct_norm and real_ct_norm.exists())
    has_real_patho = bool(real_patho and real_patho.exists())
    ct_meta: dict[str, Any] = {}
    if has_real_ct and real_assets_dir and (real_assets_dir / "ct_meta.json").exists():
        try:
            ct_meta = json.loads((real_assets_dir / "ct_meta.json").read_text(encoding="utf-8"))
        except Exception:
            ct_meta = {}

    sources_used: list[str] = []
    if using_real_openi:
        sources_used.append("NIH Open-i PA/Lateral radiographs")
    if has_real_ct:
        sources_used.append("TCIA LIDC-IDRI chest CT (HU)")
    if has_real_patho:
        sources_used.append("LC25000 lung adenocarcinoma H&E")
    if sources_used:
        provenance_suffix = (
            "Curated multi-source demonstration case integrating real open-access medical imaging: "
            + ", ".join(sources_used)
            + "."
        )
    else:
        provenance_suffix = (
            "Curated multi-source demonstration case (local synthetic HU/CXR phantoms ready for "
            "NIH Open-i, TCIA LIDC-IDRI CT & LC25000 H&E swap)."
        )

    # ------------------------------------------------------------------
    # CASE-001: Multi-View (PA + Lateral) + Longitudinal (Prior CXR) -> SUPPORTED
    # ------------------------------------------------------------------
    c1_dir = cases_dir / "CASE-001"
    c1_dir.mkdir(parents=True, exist_ok=True)
    if "opacity_paired" in picked:
        shutil.copyfile(picked["opacity_paired"] / "pa.png", c1_dir / "pa.png")
        shutil.copyfile(picked["opacity_paired"] / "lateral.png", c1_dir / "lateral.png")
    else:
        _make_cxr_phantom(c1_dir / "pa.png", view="PA", lesion="rll_consolidation", seed=11)
        _make_cxr_phantom(c1_dir / "lateral.png", view="LATERAL", lesion="rll_consolidation", seed=12)
    prior_src = picked.get("normal_pa") or picked.get("normal_paired")
    if prior_src:
        shutil.copyfile(prior_src / "pa.png", c1_dir / "prior_pa.png")
    else:
        _make_cxr_phantom(c1_dir / "prior_pa.png", view="PA", lesion=None, seed=13)
    _make_distractor_image(c1_dir / "distractor_ecg.png", "Distractor: Baseline ECG")
    _make_distractor_image(c1_dir / "distractor_foot.png", "Distractor: 2023 Foot XR")
    _make_distractor_image(c1_dir / "distractor_us.png", "Distractor: Abdominal US")

    case1 = {
        "case_id": "CASE-001",
        "title": "Acute Right Lower Lobe Pneumonia (Multi-View + Longitudinal)",
        "scenario_tag": "Multi-view + Longitudinal",
        "provenance_disclosure": provenance_suffix,
        "patient": {
            "anonymized_id": "ANON-THOR-001",
            "age": 54,
            "sex": "M",
            "chief_complaint": "Persistent productive cough, fever, and exertional dyspnea for 6 days",
            "history_of_present_illness": "Non-smoker presenting with 6-day productive cough, low-grade fever (38.3 C), and right-sided pleuritic discomfort. Baseline chest radiograph 6 months ago was clear.",
            "risk_factors": ["Recent upper respiratory infection"],
            "vitals": {"Temp": "38.3 C", "SpO2": "95% RA", "HR": "96 bpm"},
        },
        "studies": [
            {
                "study_id": "S1_PA_CXR",
                "modality": "CXR",
                "view": "PA Frontal",
                "date": "2026-12-18",
                "description": "Current frontal PA chest radiograph",
                "file_path": "pa.png",
                "clinical_priority": "primary",
                "structured_data": {
                    "mock_cxr": {
                        "top_findings": {"Consolidation": 0.87, "Pneumonia": 0.84, "Infiltration": 0.71, "Effusion": 0.14},
                        "primary_pathology": "Right lower lobe consolidation",
                        "confidence": 0.87,
                        "finding_polarity": "positive",
                        "seed_roi": {"ymin": 0.56, "xmin": 0.25, "ymax": 0.74, "xmax": 0.44, "label": "RLL Consolidation", "confidence": 0.87, "source": "gradcam"},
                    },
                    "mock_vlm": {
                        "finding_summary": "Focal airspace opacity in the right lower zone obscuring the medial right hemidiaphragm, suspicious for right lower lobe pneumonia/consolidation.",
                        "key_pathology": "Right lower lobe consolidation",
                        "finding_polarity": "positive",
                        "confidence": 0.88,
                    },
                },
            },
            {
                "study_id": "S2_LAT_CXR",
                "modality": "CXR",
                "view": "Lateral",
                "date": "2026-12-18",
                "description": "Current lateral chest radiograph for anatomical localization",
                "file_path": "lateral.png",
                "clinical_priority": "confirmatory",
                "structured_data": {
                    "mock_cxr": {
                        "top_findings": {"Consolidation": 0.85, "Pneumonia": 0.82, "Infiltration": 0.68},
                        "primary_pathology": "Posterior right lower lobe consolidation",
                        "confidence": 0.85,
                        "finding_polarity": "positive",
                        "seed_roi": {"ymin": 0.56, "xmin": 0.47, "ymax": 0.73, "xmax": 0.65, "label": "Posterior RLL Opacity", "confidence": 0.85, "source": "gradcam"},
                    },
                    "mock_vlm": {
                        "finding_summary": "Lateral view confirms focal airspace opacity localized posteriorly in the lower lobe (spine sign positive), concordant with frontal PA findings.",
                        "key_pathology": "Posterior lower lobe consolidation",
                        "finding_polarity": "positive",
                        "confidence": 0.89,
                    },
                },
            },
            {
                "study_id": "S3_PRIOR_CXR",
                "modality": "PRIOR_CXR",
                "view": "Prior PA (-6 months)",
                "date": "2026-06-12",
                "description": "Historical baseline frontal chest radiograph from 6 months prior",
                "file_path": "prior_pa.png",
                "clinical_priority": "confirmatory",
                "structured_data": {
                    "mock_cxr": {
                        "top_findings": {"Consolidation": 0.08, "Pneumonia": 0.07, "Effusion": 0.05},
                        "primary_pathology": "Normal clear baseline lungs",
                        "confidence": 0.93,
                        "finding_polarity": "negative",
                        "seed_roi": None,
                    },
                    "mock_vlm": {
                        "finding_summary": "Prior frontal radiograph from 6 months ago demonstrates clear bilateral lung fields with no lower-zone opacity, confirming the current consolidation is an acute interval development.",
                        "key_pathology": "Normal prior baseline",
                        "finding_polarity": "negative",
                        "confidence": 0.94,
                    },
                },
            },
            {
                "study_id": "S4_ECG_OLD",
                "modality": "ECG",
                "view": "12-Lead Resting ECG (2025)",
                "date": "2025-11-04",
                "description": "Routine screening ECG from prior annual checkup",
                "file_path": "distractor_ecg.png",
                "clinical_priority": "auxiliary",
                "structured_data": {},
            },
            {
                "study_id": "S5_FOOT_XR",
                "modality": "CXR",
                "view": "Old Right Ankle/Foot XR (2023)",
                "date": "2023-08-20",
                "description": "Unrelated prior orthopedic radiograph",
                "file_path": "distractor_foot.png",
                "clinical_priority": "auxiliary",
                "structured_data": {},
            },
            {
                "study_id": "S6_ABD_US",
                "modality": "US",
                "view": "Abdominal Ultrasound (2024)",
                "date": "2024-05-11",
                "description": "Unrelated prior hepatobiliary ultrasound",
                "file_path": "distractor_us.png",
                "clinical_priority": "auxiliary",
                "structured_data": {},
            },
        ],
        "ground_truth": {
            "primary_diagnosis": "Acute Right Lower Lobe Community-Acquired Pneumonia",
            "differential_diagnoses": [
                "Acute right lower lobe bacterial pneumonia",
                "Segmental atelectasis with superimposed infection",
            ],
            "expected_status": "SUPPORTED",
            "patient_summary_en": {
                "summary": "Your chest X-rays (front and side views) show a new patch of lung infection (pneumonia) in the lower right lung compared with your clear X-ray from 6 months ago. Your doctor has reviewed and verified these results.",
                "next_steps": "1. Complete the full course of prescribed medication as directed by your doctor.\n2. Rest, stay hydrated, and attend your follow-up visit to confirm the lung shadow clears.\n3. Go to the Emergency Department immediately if you experience worsening shortness of breath, high fever, or chest pain.",
            },
            "patient_summary_yue_hk": {
                "summary": "今次正面同側面肺片顯示你右邊肺底部出現一處新嘅發炎陰影（肺炎），對比返六個月前正常嘅舊肺片，確定係近期新出現嘅感染。註冊醫生已經核實有關結果。",
                "next_steps": "1. 請跟足醫生處方準時食完所有藥物，唔好自己停藥。\n2. 多休息、飲多啲暖水，並按預約時間覆診再照肺，確保陰影完全消散。\n3. 如果出現氣促加重、持續發高燒或者胸口痛，請即刻去急症室求醫。",
            },
        },
    }
    (c1_dir / "metadata.json").write_text(json.dumps(case1, indent=2, ensure_ascii=False), encoding="utf-8")

    # ------------------------------------------------------------------
    # CASE-002: Multi-Modal (PA CXR + Multi-Window CT + Pathology) -> SUPPORTED
    # ------------------------------------------------------------------
    c2_dir = cases_dir / "CASE-002"
    c2_dir.mkdir(parents=True, exist_ok=True)
    nodule_src = picked.get("nodule_pa") or picked.get("opacity_pa")
    if nodule_src:
        shutil.copyfile(nodule_src / "pa.png", c2_dir / "pa.png")
    else:
        _make_cxr_phantom(c2_dir / "pa.png", view="PA", lesion="rul_nodule", seed=21)
    if has_real_ct and real_ct_nod:
        shutil.copyfile(real_ct_nod, c2_dir / "ct_volume.npy")
    else:
        _make_ct_hu_volume(c2_dir / "ct_volume.npy", has_nodule=True, seed=22)
    if has_real_patho and real_patho:
        shutil.copyfile(real_patho, c2_dir / "pathology.png")
    else:
        _make_pathology_patch(c2_dir / "pathology.png", seed=23)
    _make_distractor_image(c2_dir / "distractor_ecg.png", "Distractor: Routine ECG")
    _make_distractor_image(c2_dir / "distractor_us.png", "Distractor: Thyroid US")
    _make_distractor_image(c2_dir / "distractor_knee.png", "Distractor: Knee XR")

    c2_default_slice = int(ct_meta.get("nodule_default_slice", 8))
    c2_nod_bbox = ct_meta.get("nodule_bbox") or {"ymin": 0.37, "xmin": 0.24, "ymax": 0.52, "xmax": 0.39}

    case2 = {
        "case_id": "CASE-002",
        "title": "Right Upper Lobe Pulmonary Nodule / Adenocarcinoma (CXR + CT + Pathology)",
        "scenario_tag": "Multi-modal (CXR + CT + Pathology)",
        "provenance_disclosure": provenance_suffix,
        "patient": {
            "anonymized_id": "ANON-THOR-002",
            "age": 68,
            "sex": "M",
            "chief_complaint": "Intermittent hemoptysis and 5 kg unintentional weight loss over 3 months",
            "history_of_present_illness": "40-pack-year former smoker presenting with blood-streaked sputum, progressive fatigue, and weight loss. Referred for multi-modal thoracic workup.",
            "risk_factors": ["40 pack-year smoking history", "Age > 65", "Hemoptysis"],
            "vitals": {"Temp": "36.8 C", "SpO2": "96% RA", "HR": "82 bpm"},
        },
        "studies": [
            {
                "study_id": "S1_PA_CXR",
                "modality": "CXR",
                "view": "PA Frontal",
                "date": "2026-12-10",
                "description": "Initial frontal chest radiograph showing suspicious right upper-zone nodule",
                "file_path": "pa.png",
                "clinical_priority": "primary",
                "structured_data": {
                    "mock_cxr": {
                        "top_findings": {"Nodule": 0.89, "Mass": 0.78, "Lung Lesion": 0.86, "Consolidation": 0.19},
                        "primary_pathology": "Suspicious right upper lobe pulmonary nodule",
                        "confidence": 0.89,
                        "finding_polarity": "positive",
                        "seed_roi": {"ymin": 0.34, "xmin": 0.27, "ymax": 0.47, "xmax": 0.39, "label": "RUL Pulmonary Nodule", "confidence": 0.89, "source": "gradcam"},
                    },
                    "mock_vlm": {
                        "finding_summary": "Solitary rounded opacity/nodule (~16 mm) in the right upper-mid lung zone; high-risk smoking and hemoptysis history warrants multi-window chest CT per Fleischner criteria.",
                        "key_pathology": "Solitary pulmonary nodule (>8mm)",
                        "finding_polarity": "positive",
                        "confidence": 0.88,
                    },
                },
            },
            {
                "study_id": "S2_CHEST_CT",
                "modality": "CT",
                "view": "Axial Chest CT",
                "date": "2026-12-12",
                "description": "Thin-section non-contrast thoracic CT volume (16 key axial slices, raw HU)",
                "file_path": "ct_volume.npy",
                "num_slices": 16,
                "default_slice": c2_default_slice,
                "default_window": "lung",
                "clinical_priority": "confirmatory",
                "structured_data": {
                    "mock_vlm": {
                        "finding_summary": "Spiculated solid pulmonary nodule confirmed on Lung Window axial chest CT without benign calcification; no gross bulky mediastinal lymphadenopathy on Mediastinal Window. Highly suspicious for primary bronchogenic malignancy.",
                        "key_pathology": "Spiculated solid pulmonary nodule",
                        "finding_polarity": "positive",
                        "confidence": 0.93,
                        "proposed_roi": {
                            "ymin": c2_nod_bbox["ymin"],
                            "xmin": c2_nod_bbox["xmin"],
                            "ymax": c2_nod_bbox["ymax"],
                            "xmax": c2_nod_bbox["xmax"],
                            "label": "Spiculated CT Nodule",
                            "confidence": 0.93,
                            "source": "vlm_medgemma",
                        },
                    }
                },
            },
            {
                "study_id": "S3_PATHOLOGY",
                "modality": "PATHOLOGY",
                "view": "CT-Guided Biopsy H&E (20x)",
                "date": "2026-12-16",
                "description": "Core biopsy histopathology patch and pathology summary",
                "file_path": "pathology.png",
                "clinical_priority": "confirmatory",
                "structured_data": {
                    "mock_vlm": {
                        "finding_summary": "H&E histology demonstrates invasive atypical glandular proliferation with hyperchromatic nuclei (TTF-1 positive), confirming primary pulmonary adenocarcinoma.",
                        "key_pathology": "Primary lung adenocarcinoma",
                        "finding_polarity": "positive",
                        "confidence": 0.96,
                    }
                },
            },
            {
                "study_id": "S4_ECG_ROUTINE",
                "modality": "ECG",
                "view": "Routine ECG",
                "date": "2026-12-01",
                "description": "Normal sinus rhythm screening ECG",
                "file_path": "distractor_ecg.png",
                "clinical_priority": "auxiliary",
                "structured_data": {},
            },
            {
                "study_id": "S5_THYROID_US",
                "modality": "US",
                "view": "Thyroid Ultrasound (2024)",
                "date": "2024-09-14",
                "description": "Unrelated prior thyroid screening scan",
                "file_path": "distractor_us.png",
                "clinical_priority": "auxiliary",
                "structured_data": {},
            },
            {
                "study_id": "S6_KNEE_XR",
                "modality": "CXR",
                "view": "Left Knee Radiograph (2023)",
                "date": "2023-03-08",
                "description": "Unrelated prior knee radiograph",
                "file_path": "distractor_knee.png",
                "clinical_priority": "auxiliary",
                "structured_data": {},
            },
        ],
        "ground_truth": {
            "primary_diagnosis": "Primary Right Upper Lobe Lung Adenocarcinoma (Imaging-Pathology Concordant)",
            "differential_diagnoses": [
                "Primary pulmonary adenocarcinoma (biopsy-confirmed)",
                "Staging evaluation required for hilar/distant disease",
            ],
            "expected_status": "SUPPORTED",
            "patient_summary_en": {
                "summary": "Your chest X-ray, detailed chest CT scan, and tissue biopsy all point to an abnormal growth (lung adenocarcinoma) in the upper right lung. Your specialist team has carefully verified all three tests together so treatment planning can start promptly.",
                "next_steps": "1. Meet with your respiratory/oncology specialist to review staging and personalized treatment options.\n2. Bring a family member and this approved summary to your consultation.\n3. Seek urgent medical attention if coughing up blood increases or breathing becomes difficult.",
            },
            "patient_summary_yue_hk": {
                "summary": "綜合肺片、胸部電腦掃描（CT）同埋抽組織化驗結果，確認你右邊肺上部有一個異常腫塊（肺腺癌）。醫生已經詳細對比過全部三項檢查，會盡快同你傾下一步最合適嘅治療方案。",
                "next_steps": "1. 請帶同家人準時出席胸肺科／腫瘤科專科覆診，商討詳細分期及治療計劃。\n2. 覆診時請帶備呢份由醫生簽署嘅摘要同二維碼。\n3. 如果咳血量增加、呼吸困難或者胸口痛，請即刻前往急症室。",
            },
        },
    }
    (c2_dir / "metadata.json").write_text(json.dumps(case2, indent=2, ensure_ascii=False), encoding="utf-8")

    # ------------------------------------------------------------------
    # CASE-003: Cross-Modal Conflict Showcase -> CONFLICTING (Safety)
    # ------------------------------------------------------------------
    c3_dir = cases_dir / "CASE-003"
    c3_dir.mkdir(parents=True, exist_ok=True)
    c3_pa_src = picked.get("opacity_pa") or picked.get("opacity_paired")
    if c3_pa_src:
        shutil.copyfile(c3_pa_src / "pa.png", c3_dir / "pa.png")
    else:
        _make_cxr_phantom(c3_dir / "pa.png", view="PA", lesion="superimposition_artifact", seed=31)
    if "normal_paired" in picked:
        shutil.copyfile(picked["normal_paired"] / "lateral.png", c3_dir / "lateral.png")
    else:
        _make_cxr_phantom(c3_dir / "lateral.png", view="LATERAL", lesion=None, seed=32)
    if has_real_ct and real_ct_norm:
        shutil.copyfile(real_ct_norm, c3_dir / "ct_volume.npy")
    else:
        _make_ct_hu_volume(c3_dir / "ct_volume.npy", has_nodule=False, seed=33)
    _make_distractor_image(c3_dir / "distractor_ecg.png", "Distractor: Normal ECG")
    _make_distractor_image(c3_dir / "distractor_us.png", "Distractor: Renal US")

    case3 = {
        "case_id": "CASE-003",
        "title": "Suspected Pneumonia vs. Anatomical Superimposition (Cross-Modal Conflict)",
        "scenario_tag": "Cross-Modal Conflict (Safety Showcase)",
        "provenance_disclosure": provenance_suffix,
        "patient": {
            "anonymized_id": "ANON-THOR-003",
            "age": 47,
            "sex": "F",
            "chief_complaint": "Mild dry cough and atypical right lower chest discomfort",
            "history_of_present_illness": "Afebrile outpatient with mild cough. Preliminary frontal chest X-ray raised concern for right lower-zone pneumonia, prompting orthogonal lateral view, chest CT, and inflammatory markers.",
            "risk_factors": ["Non-smoker", "Afebrile"],
            "vitals": {"Temp": "36.7 C", "SpO2": "99% RA", "HR": "74 bpm"},
        },
        "studies": [
            {
                "study_id": "S1_PA_CXR",
                "modality": "CXR",
                "view": "PA Frontal",
                "date": "2026-12-19",
                "description": "Frontal PA chest radiograph showing apparent right lower-zone haze",
                "file_path": "pa.png",
                "clinical_priority": "primary",
                "structured_data": {
                    "mock_cxr": {
                        "top_findings": {"Pneumonia": 0.72, "Consolidation": 0.66, "Infiltration": 0.59, "Effusion": 0.11},
                        "primary_pathology": "Apparent right lower-zone opacity (possible pneumonia)",
                        "confidence": 0.72,
                        "finding_polarity": "positive",
                        "seed_roi": {"ymin": 0.58, "xmin": 0.28, "ymax": 0.74, "xmax": 0.46, "label": "Suspected RLL Opacity", "confidence": 0.72, "source": "gradcam"},
                    },
                    "mock_vlm": {
                        "finding_summary": "Hazy focal opacity projected over the right lower lung zone on frontal view alone, raising initial suspicion for possible pneumonia vs. overlying soft-tissue/rib superimposition.",
                        "key_pathology": "Suspected right lower-zone pneumonia",
                        "finding_polarity": "positive",
                        "confidence": 0.71,
                    },
                },
            },
            {
                "study_id": "S2_LAT_CXR",
                "modality": "CXR",
                "view": "Lateral",
                "date": "2026-12-19",
                "description": "Orthogonal lateral chest radiograph",
                "file_path": "lateral.png",
                "clinical_priority": "confirmatory",
                "structured_data": {
                    "mock_cxr": {
                        "top_findings": {"Pneumonia": 0.07, "Consolidation": 0.06, "Effusion": 0.04},
                        "primary_pathology": "Normal clear lateral chest radiograph",
                        "confidence": 0.93,
                        "finding_polarity": "negative",
                        "seed_roi": None,
                    },
                    "mock_vlm": {
                        "finding_summary": "Clear retrocardiac and posterior lower-lobe airspaces on lateral radiograph; no correlate for the suspected frontal opacity.",
                        "key_pathology": "Normal lateral radiograph",
                        "finding_polarity": "negative",
                        "confidence": 0.92,
                    },
                },
            },
            {
                "study_id": "S3_CHEST_CT",
                "modality": "CT",
                "view": "Axial Chest CT",
                "date": "2026-12-19",
                "description": "Thin-section chest CT volume (16 slices, raw HU)",
                "file_path": "ct_volume.npy",
                "num_slices": 16,
                "default_slice": 8,
                "default_window": "lung",
                "clinical_priority": "confirmatory",
                "structured_data": {
                    "mock_vlm": {
                        "finding_summary": "Lung-window axial CT demonstrates completely clear bilateral lung parenchyma with no consolidation, ground-glass opacity, or pleural effusion. Confirms frontal X-ray shadow was projectional superimposition.",
                        "key_pathology": "Normal lung parenchyma on CT",
                        "finding_polarity": "negative",
                        "confidence": 0.96,
                        "proposed_roi": None,
                    }
                },
            },
            {
                "study_id": "S4_LAB_PANEL",
                "modality": "LAB",
                "view": "CBC & Inflammatory Markers (WBC / CRP)",
                "date": "2026-12-19",
                "description": "Same-day venous blood inflammatory panel",
                "file_path": None,
                "clinical_priority": "confirmatory",
                "structured_data": {
                    "summary": "Normal inflammatory panel: WBC 6.2 x10^9/L (ref 4.0-10.0), Neutrophils 56%, CRP 1.4 mg/L (ref <5.0), Procalcitonin <0.05 ng/mL — no laboratory evidence of bacterial pneumonia.",
                    "finding_polarity": "negative",
                    "key_pathology": "Normal WBC and CRP",
                    "confidence": 0.95,
                    "values": {"WBC": "6.2 x10^9/L (Normal)", "CRP": "1.4 mg/L (Normal)", "Procalcitonin": "<0.05 ng/mL (Normal)"},
                },
            },
            {
                "study_id": "S5_ECG_ROUTINE",
                "modality": "ECG",
                "view": "Baseline ECG",
                "date": "2026-12-19",
                "description": "Routine resting ECG",
                "file_path": "distractor_ecg.png",
                "clinical_priority": "auxiliary",
                "structured_data": {},
            },
            {
                "study_id": "S6_RENAL_US",
                "modality": "US",
                "view": "Renal Ultrasound (2024)",
                "date": "2024-02-10",
                "description": "Unrelated prior renal ultrasound",
                "file_path": "distractor_us.png",
                "clinical_priority": "auxiliary",
                "structured_data": {},
            },
        ],
        "ground_truth": {
            "primary_diagnosis": "No Pneumonia — Anatomical Superimposition Artifact (Cross-Modal Conflict)",
            "differential_diagnoses": [
                "Anatomical superimposition artifact on frontal CXR",
                "Non-infectious mild airway irritation / GERD cough",
            ],
            "expected_status": "CONFLICTING",
        },
    }
    (c3_dir / "metadata.json").write_text(json.dumps(case3, indent=2, ensure_ascii=False), encoding="utf-8")

    return ["CASE-001", "CASE-002", "CASE-003"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare 3 Golden Cases for MedCase Agent")
    parser.add_argument("--cases-dir", type=Path, default=PROJECT_ROOT / "data" / "cases")
    parser.add_argument("--openi-dir", type=Path, default=None)
    parser.add_argument("--real-assets-dir", type=Path, default=None)
    args = parser.parse_args()
    created = prepare_all(args.cases_dir, args.openi_dir, args.real_assets_dir)
    print(f"Prepared {len(created)} golden cases in {args.cases_dir}: {', '.join(created)}")


if __name__ == "__main__":
    main()
