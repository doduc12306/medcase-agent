from __future__ import annotations

from pathlib import Path

from backend.mcp_servers import retrieval_server, verification_server, vision_server
from backend.models.medsam_segmenter import detect_ct_nodule_blob_fallback


def test_list_patient_studies_metadata_only() -> None:
    res = retrieval_server.list_patient_studies("CASE-001")
    assert res["case_id"] == "CASE-001"
    assert res["total_studies"] == 6
    assert len(res["studies"]) == 6
    # Metadata-only response must not embed raw pixel paths
    assert "image_path" not in res["studies"][0]


def test_ct_windowing_differs_across_presets() -> None:
    lung = retrieval_server.fetch_ct_slice("CASE-002", "S2_CHEST_CT", slice_index=8, window="lung")
    med = retrieval_server.fetch_ct_slice("CASE-002", "S2_CHEST_CT", slice_index=8, window="mediastinal")
    bone = retrieval_server.fetch_ct_slice("CASE-002", "S2_CHEST_CT", slice_index=8, window="bone")

    p_lung = Path(lung["image_path"])
    p_med = Path(med["image_path"])
    p_bone = Path(bone["image_path"])
    assert p_lung.exists() and p_med.exists() and p_bone.exists()

    # Different HU windows must produce distinct rendered PNG bytes
    assert p_lung.read_bytes() != p_med.read_bytes()
    assert p_med.read_bytes() != p_bone.read_bytes()
    assert lung["ct_meta"]["window_level_hu"] == -600.0
    assert med["ct_meta"]["window_level_hu"] == 40.0
    assert bone["ct_meta"]["window_level_hu"] == 300.0


def test_ct_nodule_blob_fallback_localizes_nodule() -> None:
    lung = retrieval_server.fetch_ct_slice("CASE-002", "S2_CHEST_CT", slice_index=8, window="lung")
    roi = detect_ct_nodule_blob_fallback(Path(lung["image_path"]), label="Solid nodule")
    assert roi is not None
    assert roi.source == "ct_blob_fallback"
    assert 0.0 <= roi.xmin < roi.xmax <= 1.0
    assert 0.0 <= roi.ymin < roi.ymax <= 1.0
    assert len(roi.contour) >= 12
    # Must NOT hallucinate a nodule on CASE-003's normal lung CT
    normal_lung = retrieval_server.fetch_ct_slice("CASE-003", "S3_CHEST_CT", slice_index=8, window="lung")
    assert detect_ct_nodule_blob_fallback(Path(normal_lung["image_path"]), label="Normal") is None


def test_fastmcp_servers_initialized() -> None:
    assert retrieval_server.mcp is not None
    assert vision_server.mcp is not None
    assert verification_server.mcp is not None
    g = verification_server.query_clinical_guideline("spiculated pulmonary nodule smoker hemoptysis", top_k=2)
    assert g["count"] >= 1
    assert any("FLEISCHNER" in item["id"] for item in g["guidelines"])
