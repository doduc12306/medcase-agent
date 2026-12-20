from __future__ import annotations

from typing import Any

from backend.mcp_servers.factory import create_fastmcp
from backend.schemas.case import CTWindowPreset
from backend.services.case_store import CaseStore

mcp = create_fastmcp("medcase-retrieval-server")
_store = CaseStore()


@mcp.tool()
def list_patient_studies(case_id: str) -> dict[str, Any]:
    """Return anonymized patient profile and metadata-only study index (zero pixels loaded)."""
    case = _store.get_case(case_id)
    return {
        "case_id": case.case_id,
        "title": case.title,
        "scenario_tag": case.scenario_tag,
        "provenance_disclosure": case.provenance_disclosure,
        "patient": case.patient.model_dump(),
        "total_studies": len(case.studies),
        "studies": [
            {
                "study_id": s.study_id,
                "modality": s.modality,
                "view": s.view,
                "date": s.date,
                "description": s.description,
                "num_slices": s.num_slices,
                "default_slice": s.default_slice,
                "default_window": s.default_window,
            }
            for s in case.studies
        ],
    }


@mcp.tool()
def fetch_imaging_view(case_id: str, study_id: str) -> dict[str, Any]:
    """On-demand retrieval of a single radiograph view (PA, Lateral, or Prior CXR)."""
    study = _store.get_study(case_id, study_id)
    img_path = _store.resolve_study_path(case_id, study_id)
    return {
        "case_id": case_id,
        "study_id": study.study_id,
        "modality": study.modality,
        "view": study.view,
        "date": study.date,
        "description": study.description,
        "image_path": str(img_path) if img_path else None,
        "asset_url": f"/api/assets/{case_id}/{study.study_id}",
        "study_hint": study.structured_data,
    }


@mcp.tool()
def fetch_ct_slice(
    case_id: str,
    study_id: str,
    slice_index: int | None = None,
    window: CTWindowPreset = "lung",
) -> dict[str, Any]:
    """On-demand retrieval and clinical HU windowing of a specific CT slice."""
    study = _store.get_study(case_id, study_id)
    idx = study.default_slice if slice_index is None else slice_index
    out_path, meta = _store.render_ct_slice_to_file(case_id, study_id, slice_index=idx, window=window)
    return {
        "case_id": case_id,
        "study_id": study.study_id,
        "modality": study.modality,
        "view": f"{study.view} ({window.title()} Window, Slice {meta['slice_index'] + 1}/{meta['num_slices']})",
        "date": study.date,
        "image_path": str(out_path),
        "asset_url": f"/api/assets/{case_id}/{study.study_id}?slice_index={meta['slice_index']}&window={window}",
        "ct_meta": meta,
        "study_hint": study.structured_data,
    }


@mcp.tool()
def fetch_pathology_or_lab(case_id: str, study_id: str) -> dict[str, Any]:
    """On-demand retrieval of histopathology patch/report or laboratory biomarkers."""
    study = _store.get_study(case_id, study_id)
    img_path = _store.resolve_study_path(case_id, study_id)
    return {
        "case_id": case_id,
        "study_id": study.study_id,
        "modality": study.modality,
        "view": study.view,
        "date": study.date,
        "description": study.description,
        "image_path": str(img_path) if img_path else None,
        "asset_url": f"/api/assets/{case_id}/{study.study_id}" if img_path else None,
        "structured_data": study.structured_data,
    }


if __name__ == "__main__":
    mcp.run()
