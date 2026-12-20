from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.mcp_servers.factory import create_fastmcp
from backend.models.cxr_analyzer import CXRAnalyzer
from backend.models.medgemma_vlm import MedGemmaVLM
from backend.models.medsam_segmenter import MedSAMSegmenter
from backend.services.case_store import CaseStore

mcp = create_fastmcp("medcase-vision-server")
_store = CaseStore()
_cxr = CXRAnalyzer()
_vlm = MedGemmaVLM()
_medsam = MedSAMSegmenter()


@mcp.tool()
def analyze_cxr(case_id: str, study_id: str) -> dict[str, Any]:
    """Run TorchXRayVision + Grad-CAM on a chest X-ray and save its attention heatmap."""
    study = _store.get_study(case_id, study_id)
    img_path = _store.resolve_study_path(case_id, study_id)
    if img_path is None:
        raise FileNotFoundError(f"CXR study '{study_id}' has no image file")
    heatmap_path = _store.get_heatmap_path(case_id, study_id)
    result = _cxr.analyze(img_path, study_hint=study.structured_data, heatmap_out_path=heatmap_path)
    result["heatmap_url"] = f"/api/assets/{case_id}/{study_id}/heatmap"
    return result


@mcp.tool()
def analyze_medical_image(
    case_id: str,
    study_id: str,
    modality: str,
    clinical_question: str,
    image_path: str | None = None,
) -> dict[str, Any]:
    """Run MedGemma-1.5-4B-it specialist analysis on CXR, windowed CT slice, or pathology image."""
    study = _store.get_study(case_id, study_id)
    resolved = Path(image_path) if image_path else _store.resolve_study_path(case_id, study_id)
    if resolved is None:
        raise FileNotFoundError(f"Study '{study_id}' has no visual file")
    return _vlm.analyze_image(
        image_path=resolved,
        modality=modality,
        clinical_question=clinical_question,
        study_hint=study.structured_data,
    )


@mcp.tool()
def segment_lesion_roi(
    case_id: str,
    study_id: str,
    modality: str,
    image_path: str | None = None,
    seed_box: dict[str, Any] | None = None,
    label: str = "lesion",
) -> dict[str, Any]:
    """Run MedSAM lesion contour refinement (with automatic CT lung-nodule blob fallback)."""
    resolved = Path(image_path) if image_path else _store.resolve_study_path(case_id, study_id)
    if resolved is None:
        return {"segmented": False, "roi": None, "area_ratio": 0.0, "backend": "no-image"}
    return _medsam.segment(
        image_path=resolved,
        modality=modality,
        seed_box=seed_box,
        label=label,
    )


if __name__ == "__main__":
    mcp.run()
