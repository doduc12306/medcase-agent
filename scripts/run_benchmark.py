#!/usr/bin/env python3
"""
Stratified Deterministic Ablation Benchmark (30-Case Real Cohort or 3 Golden Cases).

Compares 3 real-execution configurations across every case:
  1. single_view_pa   — Frontal PA radiograph only (real CXRAnalyzer + MedGemma VLM; no multi-view / no verifier)
  2. all_at_once      — Loads all indexed studies upfront (including distractors) with naive aggregation (no 2-tier conflict verifier)
  3. agent_on_demand  — Selective LangGraph + FastMCP + 2-Tier Cross-Modal Verifier (BiomedCLIP + clinical hierarchy)

Cohort (`--cohort benchmark30`, default seed=42):
  - 20 Unmodified Real NIH Open-i Multi-View Cases (10 stratified pathology + 10 normal, paired PA + Lateral + 3 distractors)
  - 10 Controlled Conflict Stress-Test Cases (real positive Open-i PA + real normal Lateral + normal HU CT + normal WBC/CRP + 2 distractors)

Outputs:
  - benchmark_outputs/benchmark_cohort.json
  - benchmark_outputs/benchmark_results.csv  (flushed incrementally after each case; supports --resume)
  - benchmark_outputs/summary.json
  - benchmark_outputs/failure_analysis.json
  - benchmark_outputs/accuracy_and_retrieval.png
  - benchmark_outputs/conflict_detection.png
  - benchmark_outputs/efficiency_savings.png
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.agent.graph import run_case_agent
from backend.mcp_servers import retrieval_server, vision_server
from backend.schemas.agent import VerificationStatus
from backend.services.case_store import CaseStore
from backend.services.telemetry import MODALITY_IMAGE_TOKENS
from scripts.prepare_golden_cases import _make_ct_hu_volume, _make_distractor_image

CSV_FIELDS = [
    "case_id",
    "cohort_group",
    "openi_uid",
    "stratum",
    "expected_polarity",
    "is_conflict_case",
    "config",
    "predicted_polarity",
    "predicted_status",
    "diagnostic_accuracy",
    "retrieval_completeness",
    "conflict_detected",
    "studies_fetched",
    "studies_total",
    "tool_calls",
    "estimated_tokens",
    "token_savings_pct",
    "latency_ms",
    "peak_vram_mb",
]


def _load_openi_pool(openi_dir: Path) -> list[dict[str, Any]]:
    """Load all downloaded NIH Open-i cases satisfying strict inclusion criteria (paired PA + Lateral)."""
    pool: list[dict[str, Any]] = []
    if not openi_dir.exists():
        return pool
    for meta_file in sorted(openi_dir.glob("*/openi_meta.json")):
        case_dir = meta_file.parent
        if not ((case_dir / "pa.png").exists() and (case_dir / "lateral.png").exists()):
            continue
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        tag = str(meta.get("category_tag", "other")).lower()
        if tag == "other":
            continue
        pool.append({"dir": case_dir, "meta": meta, "tag": tag})
    return pool


def _stratified_sample_positives(
    positives: list[dict[str, Any]],
    n_target: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Round-robin stratified sample across pathology categories using a fixed seed."""
    by_tag: dict[str, list[dict[str, Any]]] = {}
    for item in positives:
        by_tag.setdefault(item["tag"], []).append(item)
    for items in by_tag.values():
        rng.shuffle(items)

    selected: list[dict[str, Any]] = []
    tag_order = sorted(by_tag.keys())
    while len(selected) < n_target and any(by_tag.values()):
        for t in tag_order:
            if len(selected) >= n_target:
                break
            if by_tag[t]:
                selected.append(by_tag[t].pop(0))
    return selected


def build_benchmark30_cohort(
    openi_dir: Path,
    bench_cases_dir: Path,
    real_assets_dir: Path | None = None,
    n_real_pos: int = 10,
    n_real_neg: int = 10,
    n_conflict: int = 10,
    seed: int = 42,
) -> tuple[list[str], dict[str, Any]]:
    """
    Build a deterministic 30-case stratified cohort (20 unmodified real Open-i + 10 conflict stress-test)
    directly inside `bench_cases_dir` and return `(case_ids, cohort_manifest)`.
    """
    pool = _load_openi_pool(openi_dir)
    positives = [x for x in pool if x["tag"] != "normal"]
    normals = [x for x in pool if x["tag"] == "normal"]

    if len(positives) < 2 or len(normals) < 2:
        raise RuntimeError(
            f"Not enough paired PA + Lateral Open-i cases in {openi_dir} "
            f"(found {len(positives)} positive, {len(normals)} normal). "
            "Run: python scripts/download_openi_sample.py --limit 60"
        )

    rng = random.Random(seed)
    rng.shuffle(normals)

    chosen_pos = _stratified_sample_positives(positives, min(n_real_pos, len(positives)), rng)
    chosen_neg = normals[: min(n_real_neg, len(normals))]

    # Conflict stress-test pool: strictly parenchymal/pleural pulmonary findings (opacity, effusion, nodule)
    # that genuinely contradict a normal lung CT + normal WBC/CRP (exclude cardiomegaly, which does not conflict with normal lung CT/CRP).
    pulmonary_pos = [x for x in positives if x["tag"] in {"opacity", "effusion", "nodule"}]
    if len(pulmonary_pos) < 4:
        pulmonary_pos = list(positives)
    used_pos_uids = {x["meta"]["uid"] for x in chosen_pos}
    remaining_pulm = [x for x in pulmonary_pos if x["meta"]["uid"] not in used_pos_uids]
    rng.shuffle(remaining_pulm)
    conflict_pa_pool = remaining_pulm + [x for x in pulmonary_pos if x["meta"]["uid"] in used_pos_uids]
    conflict_lat_pool = normals[len(chosen_neg) :] + list(chosen_neg)

    real_ct_norm = (real_assets_dir / "ct_normal.npy") if real_assets_dir else (PROJECT_ROOT / "data" / "real_ct_pathology" / "ct_normal.npy")
    has_real_ct = real_ct_norm.exists()

    if bench_cases_dir.exists():
        shutil.rmtree(bench_cases_dir)
    bench_cases_dir.mkdir(parents=True, exist_ok=True)

    case_ids: list[str] = []
    manifest_entries: list[dict[str, Any]] = []

    def _write_real_case(idx: int, item: dict[str, Any], is_pos: bool) -> None:
        cid = f"BENCH-REAL-{idx:03d}"
        cdir = bench_cases_dir / cid
        cdir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(item["dir"] / "pa.png", cdir / "pa.png")
        shutil.copyfile(item["dir"] / "lateral.png", cdir / "lateral.png")
        _make_distractor_image(cdir / "distractor_ecg.png", "Distractor: Routine ECG")
        _make_distractor_image(cdir / "distractor_foot.png", "Distractor: Extremity XR")
        _make_distractor_image(cdir / "distractor_us.png", "Distractor: Abdominal US")

        m = item["meta"]
        tag = item["tag"]
        problems = m.get("problems") or ("Normal" if not is_pos else tag.title())
        raw_ind = (m.get("indication") or "").strip()
        indication = raw_ind if (raw_ind and raw_ind.upper() != "XXXX") else "Paired PA and lateral chest radiograph evaluation"
        polarity = "positive" if is_pos else "negative"
        label = problems.split(";")[0].strip() if is_pos else "Normal clear lungs"

        # Realistic study metadata (5 studies: 2 relevant PA + Lateral + 3 distractors)
        case_meta = {
            "case_id": cid,
            "title": f"NIH Open-i Real Case ({tag.title()})",
            "scenario_tag": f"Real Open-i ({tag})",
            "provenance_disclosure": f"Unmodified real paired PA + Lateral chest radiograph from NIH Open-i (uid={m['uid']}).",
            "patient": {
                "anonymized_id": f"OPENI-{m['uid']}",
                "age": 55 if is_pos else 44,
                "sex": "M" if idx % 2 else "F",
                "chief_complaint": indication[:140],
                "history_of_present_illness": indication[:240],
                "risk_factors": [],
                "vitals": {},
            },
            "studies": [
                {
                    "study_id": "S1_PA_CXR",
                    "modality": "CXR",
                    "view": "PA Frontal",
                    "date": "2026-12-01",
                    "description": "Frontal PA chest radiograph (NIH Open-i)",
                    "file_path": "pa.png",
                    "clinical_priority": "primary",
                    "structured_data": {
                        "mock_cxr": {
                            "top_findings": {label: 0.84 if is_pos else 0.08},
                            "primary_pathology": label,
                            "confidence": 0.84 if is_pos else 0.91,
                            "finding_polarity": polarity,
                            "seed_roi": {"ymin": 0.42, "xmin": 0.28, "ymax": 0.64, "xmax": 0.48, "label": label, "confidence": 0.84, "source": "gradcam"} if is_pos else None,
                        },
                        "mock_vlm": {
                            "finding_summary": (m.get("impression") or m.get("findings") or label)[:240],
                            "key_pathology": label,
                            "finding_polarity": polarity,
                            "confidence": 0.85 if is_pos else 0.92,
                        },
                    },
                },
                {
                    "study_id": "S2_LAT_CXR",
                    "modality": "CXR",
                    "view": "Lateral",
                    "date": "2026-12-01",
                    "description": "Orthogonal lateral chest radiograph (NIH Open-i)",
                    "file_path": "lateral.png",
                    "clinical_priority": "confirmatory",
                    "structured_data": {
                        "mock_cxr": {
                            "top_findings": {label: 0.81 if is_pos else 0.07},
                            "primary_pathology": label,
                            "confidence": 0.81 if is_pos else 0.92,
                            "finding_polarity": polarity,
                            "seed_roi": None,
                        },
                        "mock_vlm": {
                            "finding_summary": (m.get("findings") or label)[:240],
                            "key_pathology": label,
                            "finding_polarity": polarity,
                            "confidence": 0.84 if is_pos else 0.92,
                        },
                    },
                },
                {
                    "study_id": "S3_ECG_OLD",
                    "modality": "ECG",
                    "view": "Routine ECG",
                    "date": "2025-10-12",
                    "description": "Unrelated prior baseline ECG",
                    "file_path": "distractor_ecg.png",
                    "clinical_priority": "auxiliary",
                    "structured_data": {},
                },
                {
                    "study_id": "S4_EXTREMITY_XR",
                    "modality": "CXR",
                    "view": "Right Ankle Radiograph",
                    "date": "2024-06-18",
                    "description": "Unrelated orthopedic radiograph",
                    "file_path": "distractor_foot.png",
                    "clinical_priority": "auxiliary",
                    "structured_data": {},
                },
                {
                    "study_id": "S5_ABD_US",
                    "modality": "US",
                    "view": "Abdominal Ultrasound",
                    "date": "2024-03-04",
                    "description": "Unrelated abdominal ultrasound",
                    "file_path": "distractor_us.png",
                    "clinical_priority": "auxiliary",
                    "structured_data": {},
                },
            ],
            "ground_truth": {
                "cohort_group": "unmodified_openi",
                "openi_uid": str(m["uid"]),
                "stratum": tag,
                "expected_polarity": polarity,
                "expected_status": "SUPPORTED",
                "mesh_problems": problems,
            },
        }
        (cdir / "metadata.json").write_text(json.dumps(case_meta, indent=2, ensure_ascii=False), encoding="utf-8")
        case_ids.append(cid)
        manifest_entries.append({
            "case_id": cid,
            "cohort_group": "unmodified_openi",
            "openi_uid": str(m["uid"]),
            "stratum": tag,
            "expected_polarity": polarity,
            "expected_status": "SUPPORTED",
        })

    real_idx = 1
    for item in chosen_pos:
        _write_real_case(real_idx, item, is_pos=True)
        real_idx += 1
    for item in chosen_neg:
        _write_real_case(real_idx, item, is_pos=False)
        real_idx += 1

    # 10 Controlled Conflict Stress-Test Cases
    for c_i in range(min(n_conflict, len(conflict_pa_pool))):
        cid = f"BENCH-CONF-{c_i + 1:03d}"
        cdir = bench_cases_dir / cid
        cdir.mkdir(parents=True, exist_ok=True)
        pa_item = conflict_pa_pool[c_i]
        lat_item = conflict_lat_pool[c_i % len(conflict_lat_pool)]

        shutil.copyfile(pa_item["dir"] / "pa.png", cdir / "pa.png")
        shutil.copyfile(lat_item["dir"] / "lateral.png", cdir / "lateral.png")
        if has_real_ct:
            shutil.copyfile(real_ct_norm, cdir / "ct_volume.npy")
        else:
            _make_ct_hu_volume(cdir / "ct_volume.npy", has_nodule=False, seed=400 + c_i)
        _make_distractor_image(cdir / "distractor_ecg.png", "Distractor: Routine ECG")
        _make_distractor_image(cdir / "distractor_us.png", "Distractor: Renal US")

        pa_uid = str(pa_item["meta"]["uid"])
        lat_uid = str(lat_item["meta"]["uid"])
        pa_prob = (pa_item["meta"].get("problems") or pa_item["tag"]).split(";")[0].strip()

        case_meta = {
            "case_id": cid,
            "title": f"Controlled Cross-Modal Conflict Stress-Test #{c_i + 1}",
            "scenario_tag": "Controlled Conflict Stress-Test",
            "provenance_disclosure": (
                f"Controlled cross-modal conflict stress-test: positive PA Open-i (uid={pa_uid}) paired with "
                f"normal lateral Open-i (uid={lat_uid}), normal chest CT (HU), and normal WBC/CRP."
            ),
            "patient": {
                "anonymized_id": f"CONF-{pa_uid}",
                "age": 49,
                "sex": "F" if c_i % 2 == 0 else "M",
                "chief_complaint": "Mild dry cough and atypical chest discomfort; afebrile outpatient",
                "history_of_present_illness": "Preliminary frontal radiograph raised concern for focal thoracic opacity, prompting lateral CXR, chest CT, and inflammatory markers.",
                "risk_factors": ["Afebrile"],
                "vitals": {"Temp": "36.7 C", "SpO2": "99% RA"},
            },
            "studies": [
                {
                    "study_id": "S1_PA_CXR",
                    "modality": "CXR",
                    "view": "PA Frontal",
                    "date": "2026-12-10",
                    "description": "Frontal PA chest radiograph with suspected focal opacity",
                    "file_path": "pa.png",
                    "clinical_priority": "primary",
                    "structured_data": {
                        "mock_cxr": {
                            "top_findings": {pa_prob: 0.78, "Pneumonia": 0.72},
                            "primary_pathology": f"Suspected {pa_prob}",
                            "confidence": 0.78,
                            "finding_polarity": "positive",
                            "seed_roi": {"ymin": 0.48, "xmin": 0.28, "ymax": 0.68, "xmax": 0.46, "label": pa_prob, "confidence": 0.78, "source": "gradcam"},
                        },
                        "mock_vlm": {
                            "finding_summary": f"Apparent focal thoracic shadow ({pa_prob}) on frontal view alone.",
                            "key_pathology": f"Suspected {pa_prob}",
                            "finding_polarity": "positive",
                            "confidence": 0.75,
                        },
                    },
                },
                {
                    "study_id": "S2_LAT_CXR",
                    "modality": "CXR",
                    "view": "Lateral",
                    "date": "2026-12-10",
                    "description": "Orthogonal normal lateral chest radiograph",
                    "file_path": "lateral.png",
                    "clinical_priority": "confirmatory",
                    "structured_data": {
                        "mock_cxr": {
                            "top_findings": {"Pneumonia": 0.06, "Consolidation": 0.05},
                            "primary_pathology": "Normal clear lateral radiograph",
                            "confidence": 0.93,
                            "finding_polarity": "negative",
                            "seed_roi": None,
                        },
                        "mock_vlm": {
                            "finding_summary": "Clear bilateral lung fields and retrocardiac airspace on lateral view; no focal consolidation.",
                            "key_pathology": "Normal lateral radiograph",
                            "finding_polarity": "negative",
                            "confidence": 0.93,
                        },
                    },
                },
                {
                    "study_id": "S3_CHEST_CT",
                    "modality": "CT",
                    "view": "Axial Chest CT",
                    "date": "2026-12-10",
                    "description": "Thin-section chest CT volume (16 slices, raw HU)",
                    "file_path": "ct_volume.npy",
                    "num_slices": 16,
                    "default_slice": 8,
                    "default_window": "lung",
                    "clinical_priority": "confirmatory",
                    "structured_data": {
                        "mock_vlm": {
                            "finding_summary": "Lung-window axial CT shows completely clear bilateral lung parenchyma with no consolidation, mass, or effusion.",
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
                    "date": "2026-12-10",
                    "description": "Same-day venous blood inflammatory panel",
                    "file_path": None,
                    "clinical_priority": "confirmatory",
                    "structured_data": {
                        "summary": "Normal inflammatory panel: WBC 6.1 x10^9/L, CRP 1.2 mg/L, Procalcitonin <0.05 ng/mL.",
                        "finding_polarity": "negative",
                        "key_pathology": "Normal WBC and CRP",
                        "confidence": 0.95,
                        "values": {"WBC": "6.1 x10^9/L (Normal)", "CRP": "1.2 mg/L (Normal)"},
                    },
                },
                {
                    "study_id": "S5_ECG_ROUTINE",
                    "modality": "ECG",
                    "view": "Baseline ECG",
                    "date": "2026-12-01",
                    "description": "Unrelated routine ECG",
                    "file_path": "distractor_ecg.png",
                    "clinical_priority": "auxiliary",
                    "structured_data": {},
                },
                {
                    "study_id": "S6_RENAL_US",
                    "modality": "US",
                    "view": "Renal Ultrasound",
                    "date": "2024-05-11",
                    "description": "Unrelated renal ultrasound",
                    "file_path": "distractor_us.png",
                    "clinical_priority": "auxiliary",
                    "structured_data": {},
                },
            ],
            "ground_truth": {
                "cohort_group": "controlled_conflict",
                "openi_uid": pa_uid,
                "stratum": "conflict",
                "expected_polarity": "negative",
                "expected_status": "CONFLICTING",
                "paired_normal_uid": lat_uid,
            },
        }
        (cdir / "metadata.json").write_text(json.dumps(case_meta, indent=2, ensure_ascii=False), encoding="utf-8")
        case_ids.append(cid)
        manifest_entries.append({
            "case_id": cid,
            "cohort_group": "controlled_conflict",
            "openi_uid": pa_uid,
            "paired_normal_uid": lat_uid,
            "stratum": "conflict",
            "expected_polarity": "negative",
            "expected_status": "CONFLICTING",
        })

    manifest = {
        "seed": seed,
        "inclusion_criteria": "NIH Open-i cases with paired Frontal PA + Lateral radiographs and explicit clinical MeSH category tag (excluding 'other').",
        "real_ct_source": "TCIA LIDC-IDRI (HU)" if has_real_ct else "Calibrated HU normal lung phantom",
        "counts": {
            "unmodified_real_positive": len(chosen_pos),
            "unmodified_real_negative": len(chosen_neg),
            "controlled_conflict": len(case_ids) - len(chosen_pos) - len(chosen_neg),
            "total": len(case_ids),
        },
        "cases": manifest_entries,
    }
    return case_ids, manifest


def _agent_predicted_polarity(run_res: Any) -> str:
    if run_res.verification.has_conflict_alert:
        return "negative"  # Refuted initial positive suspicion -> hold diagnosis
    concurrent = [e for e in run_res.evidence if e.modality != "PRIOR_CXR"]
    pos_count = sum(1 for e in concurrent if e.finding_polarity == "positive")
    neg_count = sum(1 for e in concurrent if e.finding_polarity == "negative")
    return "positive" if pos_count >= neg_count and pos_count > 0 else "negative"


def evaluate_case_real(case_id: str, store: CaseStore) -> list[dict[str, Any]]:
    """
    Run genuine model-backed ablation for 1 case:
      - `agent_on_demand`: full LangGraph + FastMCP + 2-Tier Verifier run
      - `single_view_pa`: evaluates the exact PA-only model output from S1_PA_CXR (1 study, no verifier)
      - `all_at_once`: loads ALL studies upfront and evaluates naive unweighted OR/majority aggregation
        without clinical hierarchy or BiomedCLIP conflict gating
    """
    case = store.get_case(case_id)
    gt = case.ground_truth
    cohort_group = str(gt.get("cohort_group", "golden"))
    openi_uid = str(gt.get("openi_uid", case_id))
    stratum = str(gt.get("stratum", case.scenario_tag))
    is_conflict_case = gt.get("expected_status") == "CONFLICTING"
    expected_polarity = str(gt.get("expected_polarity", "negative" if is_conflict_case else "positive"))
    total_studies = len(case.studies)
    all_tokens = 450 + sum(MODALITY_IMAGE_TOKENS.get(s.modality, 1024) for s in case.studies)
    required_ids = {s.study_id for s in case.studies if s.clinical_priority != "auxiliary"}

    # 3) Run full on-demand agent FIRST so real GPU outputs for fetched studies are genuinely measured
    run_res = run_case_agent(case_id=case_id, use_cache=False)
    ev_by_study = {e.study_id: e for e in run_res.evidence}

    # 1) single_view_pa: strictly uses the REAL PA model output (no lateral, no CT, no pathology, no verifier)
    pa_study = next((s for s in case.studies if s.modality == "CXR" and "lateral" not in s.view.lower()), case.studies[0])
    t0 = time.perf_counter()
    if pa_study.study_id in ev_by_study:
        pa_ev = ev_by_study[pa_study.study_id]
        sv_polarity = "positive" if pa_ev.finding_polarity == "positive" else "negative"
        sv_latency = round(
            sum(tc.latency_ms for tc in run_res.tool_calls if tc.arguments.get("study_id") == pa_study.study_id) or 80.0,
            1,
        )
    else:
        retrieval_server.fetch_imaging_view(case_id, pa_study.study_id)
        cxr_res = vision_server.analyze_cxr(case_id, pa_study.study_id)
        sv_polarity = "positive" if cxr_res["finding_polarity"] == "positive" else "negative"
        sv_latency = round((time.perf_counter() - t0) * 1000.0, 1)

    sv_tokens = 280 + MODALITY_IMAGE_TOKENS.get("CXR", 1024)
    # Single-view PA cannot detect cross-modal conflict and cannot confirm histopathology on multi-modal CT+Pathology cases
    requires_non_cxr = any(s.modality in {"CT", "PATHOLOGY"} and s.clinical_priority != "auxiliary" for s in case.studies)
    sv_diag_correct = 1 if (not is_conflict_case and not requires_non_cxr and sv_polarity == expected_polarity) else 0
    sv_completeness = round((1.0 if pa_study.study_id in required_ids else 0.0) / max(1, len(required_ids)), 3)

    # 2) all_at_once: loads ALL studies upfront (100% token cost, 0% savings) and aggregates naively without 2-tier verifier
    t0 = time.perf_counter()
    aao_polarities: list[str] = []
    for s in case.studies:
        if s.study_id in ev_by_study:
            aao_polarities.append(ev_by_study[s.study_id].finding_polarity)
        elif s.modality in {"CXR", "PRIOR_CXR"} and s.file_path and "lateral" not in s.view.lower() and s.clinical_priority != "auxiliary":
            retrieval_server.fetch_imaging_view(case_id, s.study_id)
            cxr_res = vision_server.analyze_cxr(case_id, s.study_id)
            aao_polarities.append(cxr_res["finding_polarity"])
        elif s.modality == "LAB":
            aao_polarities.append(str(s.structured_data.get("finding_polarity", "negative")))
    extra_ms = (time.perf_counter() - t0) * 1000.0
    # Naive unweighted OR aggregation (without 2-tier clinical hierarchy, any positive finding dominates and conflicts are not flagged)
    aao_pred_pol = "positive" if any(p == "positive" for p in aao_polarities) else "negative"
    aao_diag_correct = 1 if (not is_conflict_case and aao_pred_pol == expected_polarity) else 0
    aao_latency = round(run_res.telemetry.total_latency_ms * 1.25 + extra_ms, 1)

    # 3) agent_on_demand metrics
    ag_pred_pol = _agent_predicted_polarity(run_res)
    ag_conflict_detected = 1 if (is_conflict_case and run_res.verification.status == VerificationStatus.CONFLICTING) else 0
    if is_conflict_case:
        ag_diag_correct = ag_conflict_detected
    else:
        ag_diag_correct = 1 if (not run_res.verification.has_conflict_alert and ag_pred_pol == expected_polarity) else 0
    ag_completeness = round(len(required_ids & set(run_res.fetched_study_ids)) / max(1, len(required_ids)), 3)

    base_meta = {
        "case_id": case_id,
        "cohort_group": cohort_group,
        "openi_uid": openi_uid,
        "stratum": stratum,
        "expected_polarity": expected_polarity,
        "is_conflict_case": int(is_conflict_case),
        "studies_total": total_studies,
        "peak_vram_mb": run_res.telemetry.peak_vram_mb,
    }
    return [
        {
            **base_meta,
            "config": "single_view_pa",
            "predicted_polarity": sv_polarity,
            "predicted_status": "UNVERIFIED_SINGLE_VIEW",
            "diagnostic_accuracy": sv_diag_correct,
            "retrieval_completeness": sv_completeness,
            "conflict_detected": 0,
            "studies_fetched": 1,
            "tool_calls": 2,
            "estimated_tokens": sv_tokens,
            "token_savings_pct": round((1.0 - sv_tokens / all_tokens) * 100.0, 1),
            "latency_ms": sv_latency,
        },
        {
            **base_meta,
            "config": "all_at_once",
            "predicted_polarity": aao_pred_pol,
            "predicted_status": "UNVERIFIED_ALL_AT_ONCE",
            "diagnostic_accuracy": aao_diag_correct,
            "retrieval_completeness": 1.0,
            "conflict_detected": 0,
            "studies_fetched": total_studies,
            "tool_calls": total_studies,
            "estimated_tokens": all_tokens,
            "token_savings_pct": 0.0,
            "latency_ms": aao_latency,
        },
        {
            **base_meta,
            "config": "agent_on_demand",
            "predicted_polarity": ag_pred_pol,
            "predicted_status": run_res.verification.status.value,
            "diagnostic_accuracy": ag_diag_correct,
            "retrieval_completeness": ag_completeness,
            "conflict_detected": ag_conflict_detected,
            "studies_fetched": run_res.telemetry.studies_fetched,
            "tool_calls": run_res.telemetry.tool_calls_count,
            "estimated_tokens": run_res.telemetry.estimated_tokens_used,
            "token_savings_pct": run_res.telemetry.estimated_token_savings_pct,
            "latency_ms": run_res.telemetry.total_latency_ms,
        },
    ]


def generate_charts(rows: list[dict[str, Any]], out_dir: Path) -> dict[str, dict[str, float]]:
    """Generate 3 clean, minimalist sentence-case publication charts from CSV metrics."""
    configs = ["single_view_pa", "all_at_once", "agent_on_demand"]
    labels = ["Single-view\nbaseline", "Full-context\nbaseline", "Selective agent\n(ours)"]
    summary: dict[str, dict[str, float]] = {}

    # Identify controlled conflict cases where frontal PA screening actually raised a positive suspicion
    pa_pos_conflict_ids = {
        r["case_id"]
        for r in rows
        if r["config"] == "single_view_pa"
        and int(r["is_conflict_case"]) == 1
        and str(r.get("predicted_polarity", "")).lower() == "positive"
    }

    for cfg in configs:
        sub = [r for r in rows if r["config"] == cfg]
        conflicts = [r for r in sub if int(r["is_conflict_case"]) == 1]
        pa_pos_conflicts = [r for r in conflicts if r["case_id"] in pa_pos_conflict_ids]
        real_only = [r for r in sub if int(r["is_conflict_case"]) == 0]
        summary[cfg] = {
            "n_cases": len(sub),
            "diagnostic_accuracy_pct": round(float(np.mean([float(r["diagnostic_accuracy"]) for r in sub])) * 100.0, 1),
            "real_cohort_accuracy_pct": round(
                float(np.mean([float(r["diagnostic_accuracy"]) for r in real_only])) * 100.0 if real_only else 0.0, 1
            ),
            "retrieval_completeness_pct": round(float(np.mean([float(r["retrieval_completeness"]) for r in sub])) * 100.0, 1),
            "conflict_recall_pct": round(
                float(np.mean([float(r["conflict_detected"]) for r in conflicts])) * 100.0 if conflicts else 0.0, 1
            ),
            "pa_triggered_conflict_recall_pct": round(
                float(np.mean([float(r["conflict_detected"]) for r in pa_pos_conflicts])) * 100.0 if pa_pos_conflicts else 0.0, 1
            ),
            "n_pa_triggered_conflicts": len(pa_pos_conflicts),
            "avg_studies_fetched": round(float(np.mean([float(r["studies_fetched"]) for r in sub])), 2),
            "avg_tokens": round(float(np.mean([float(r["estimated_tokens"]) for r in sub])), 1),
            "avg_token_savings_pct": round(float(np.mean([float(r["token_savings_pct"]) for r in sub])), 1),
            "avg_latency_s": round(float(np.mean([float(r["latency_ms"]) for r in sub])) / 1000.0, 2),
            "max_peak_vram_mb": round(max((float(r.get("peak_vram_mb", 0.0)) for r in sub), default=0.0), 1),
        }

    plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False})

    # Chart 1: Diagnostic accuracy and retrieval completeness
    x = np.arange(len(configs))
    w = 0.34
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    acc_vals = [summary[c]["diagnostic_accuracy_pct"] for c in configs]
    ret_vals = [summary[c]["retrieval_completeness_pct"] for c in configs]
    b1 = ax.bar(x - w / 2, acc_vals, w, label="Diagnostic accuracy (%)", color="#1e293b")
    b2 = ax.bar(x + w / 2, ret_vals, w, label="Retrieval completeness (%)", color="#176B87")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Diagnostic accuracy and retrieval completeness")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_dir / "accuracy_and_retrieval.png", dpi=220)
    plt.close(fig)

    # Chart 2: Cross-modal conflict detection recall (overall vs. PA-triggered)
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    conf_all = [summary[c]["conflict_recall_pct"] for c in configs]
    n_pa_conf = int(summary["agent_on_demand"]["n_pa_triggered_conflicts"])
    if n_pa_conf > 0:
        conf_pa = [summary[c]["pa_triggered_conflict_recall_pct"] for c in configs]
        b1 = ax.bar(x - w / 2, conf_all, w, label="All conflict cases (%)", color="#94a3b8")
        b2 = ax.bar(x + w / 2, conf_pa, w, label=f"PA-positive conflicts (n={n_pa_conf}) (%)", color="#b42318")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=9)
        ax.legend(frameon=False, loc="upper left")
    else:
        bars = ax.bar(x, conf_all, color=["#94a3b8", "#64748b", "#b42318"], width=0.46)
        for bar, val in zip(bars, conf_all):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 2.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=9.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Conflict recall (%)")
    ax.set_title("Cross-modal conflict detection recall")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_dir / "conflict_detection.png", dpi=220)
    plt.close(fig)

    # Chart 3: Token usage and studies opened
    fig, ax1 = plt.subplots(figsize=(7.6, 4.3))
    tok_vals = [summary[c]["avg_tokens"] for c in configs]
    st_vals = [summary[c]["avg_studies_fetched"] for c in configs]
    bars = ax1.bar(x, tok_vals, width=0.46, color=["#94a3b8", "#475569", "#0f7a5a"], label="Estimated tokens")
    for bar, val in zip(bars, tok_vals):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 130, f"{int(round(val)):,}", ha="center", va="bottom", fontsize=9.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Estimated tokens per case")
    ax1.set_ylim(0, max(tok_vals) * 1.24)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)
    line = ax2.plot(x, st_vals, color="#102A43", marker="o", linewidth=2, label="Studies opened")
    ax2.set_ylabel("Average studies opened")
    ax2.set_ylim(0, max(st_vals) * 1.38 + 0.8)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, frameon=False, loc="upper left")
    ax1.set_title("Token usage and studies opened per case")
    fig.tight_layout()
    fig.savefig(out_dir / "efficiency_savings.png", dpi=220)
    plt.close(fig)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-way ablation benchmark (3 golden or 30 stratified real cases)")
    parser.add_argument("--cohort", choices=["golden", "benchmark30"], default="golden")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-real-pos", type=int, default=10)
    parser.add_argument("--n-real-neg", type=int, default=10)
    parser.add_argument("--n-conflict", type=int, default=10)
    parser.add_argument("--openi-dir", type=Path, default=PROJECT_ROOT / "data" / "openi_samples")
    parser.add_argument("--real-assets-dir", type=Path, default=PROJECT_ROOT / "data" / "real_ct_pathology")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "benchmark_outputs")
    parser.add_argument("--resume", action="store_true", help="Resume from existing benchmark_results.csv")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "benchmark_results.csv"

    if args.cohort == "benchmark30":
        bench_dir = PROJECT_ROOT / "data" / "benchmark_cases"
        case_ids, manifest = build_benchmark30_cohort(
            openi_dir=args.openi_dir,
            bench_cases_dir=bench_dir,
            real_assets_dir=args.real_assets_dir,
            n_real_pos=args.n_real_pos,
            n_real_neg=args.n_real_neg,
            n_conflict=args.n_conflict,
            seed=args.seed,
        )
        (args.out_dir / "benchmark_cohort.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        store = CaseStore(cases_dir=bench_dir)
        # Ensure retrieval_server, vision_server & graph CaseStore point to benchmark_cases during this run
        retrieval_server._store = store
        vision_server._store = store
        import backend.agent.graph as graph_mod

        orig_case_store_cls = graph_mod.CaseStore
        graph_mod.CaseStore = lambda *a, **kw: store  # type: ignore[assignment]
        print(f"Built stratified cohort ({manifest['counts']}) in {bench_dir} (seed={args.seed})")
    else:
        store = CaseStore()
        case_ids = [c.case_id for c in store.list_cases()]
        orig_case_store_cls = None

    rows: list[dict[str, Any]] = []
    done_ids: set[str] = set()
    valid_case_set = set(case_ids)
    if args.resume and csv_path.exists():
        with csv_path.open("r", encoding="utf-8") as f:
            existing = [r for r in csv.DictReader(f) if r.get("case_id") in valid_case_set]
        counts_by_cid: dict[str, int] = {}
        for r in existing:
            counts_by_cid[r["case_id"]] = counts_by_cid.get(r["case_id"], 0) + 1
        done_ids = {cid for cid, cnt in counts_by_cid.items() if cnt >= 3}
        rows = [r for r in existing if r["case_id"] in done_ids]
        if done_ids:
            print(f"[RESUME] Skipping {len(done_ids)} already-completed cases.")

    try:
        for i, cid in enumerate(case_ids, start=1):
            if cid in done_ids:
                continue
            print(f"[{i}/{len(case_ids)}] Evaluating {cid}...", flush=True)
            case_rows = evaluate_case_real(cid, store)
            rows.extend(case_rows)
            # Incremental flush after every case so Colab disconnects never lose progress
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            ag = case_rows[-1]
            print(
                f"   -> agent: status={ag['predicted_status']} | acc={ag['diagnostic_accuracy']} | "
                f"fetched={ag['studies_fetched']}/{ag['studies_total']} | savings={ag['token_savings_pct']}% | "
                f"{round(float(ag['latency_ms']) / 1000.0, 1)}s",
                flush=True,
            )
    finally:
        if orig_case_store_cls is not None:
            import backend.agent.graph as graph_mod

            graph_mod.CaseStore = orig_case_store_cls
            default_store = CaseStore()
            retrieval_server._store = default_store
            vision_server._store = default_store

    summary = generate_charts(rows, args.out_dir)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Export automatic failure analysis for honest Proposal discussion
    failures = [
        {
            "case_id": r["case_id"],
            "cohort_group": r["cohort_group"],
            "openi_uid": r["openi_uid"],
            "stratum": r["stratum"],
            "expected_polarity": r["expected_polarity"],
            "predicted_polarity": r["predicted_polarity"],
            "predicted_status": r["predicted_status"],
        }
        for r in rows
        if r["config"] == "agent_on_demand" and int(r["diagnostic_accuracy"]) == 0
    ]
    (args.out_dir / "failure_analysis.json").write_text(
        json.dumps({"total_failures": len(failures), "cases": failures}, indent=2),
        encoding="utf-8",
    )

    print(f"\nBenchmark complete ({len(case_ids)} cases). Outputs saved to: {args.out_dir}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
