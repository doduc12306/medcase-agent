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


def test_ct_nodule_blob_fallback_localizes_nodule(tmp_path: Path) -> None:
    from backend.models.ct_windowing import render_ct_slice_png
    from scripts.prepare_golden_cases import _make_ct_hu_volume

    # Verify fallback detector deterministically on calibrated HU phantom volumes
    nod_vol = tmp_path / "nodule.npy"
    norm_vol = tmp_path / "normal.npy"
    _make_ct_hu_volume(nod_vol, has_nodule=True, seed=101)
    _make_ct_hu_volume(norm_vol, has_nodule=False, seed=303)

    nod_png = tmp_path / "nodule_lung.png"
    norm_png = tmp_path / "normal_lung.png"
    nod_bytes, _ = render_ct_slice_png(nod_vol, slice_index=8, window="lung")
    norm_bytes, _ = render_ct_slice_png(norm_vol, slice_index=8, window="lung")
    nod_png.write_bytes(nod_bytes)
    norm_png.write_bytes(norm_bytes)

    roi = detect_ct_nodule_blob_fallback(nod_png, label="Solid nodule")
    assert roi is not None
    assert roi.source == "ct_blob_fallback"
    assert 0.0 <= roi.xmin < roi.xmax <= 1.0
    assert 0.0 <= roi.ymin < roi.ymax <= 1.0
    assert len(roi.contour) >= 12
    # Must NOT hallucinate a nodule on a clean normal lung phantom
    assert detect_ct_nodule_blob_fallback(norm_png, label="Normal") is None


def test_fastmcp_servers_initialized() -> None:
    assert retrieval_server.mcp is not None
    assert vision_server.mcp is not None
    assert verification_server.mcp is not None
    g = verification_server.query_clinical_guideline("spiculated pulmonary nodule smoker hemoptysis", top_k=2)
    assert g["count"] >= 1
    assert any("FLEISCHNER" in item["id"] for item in g["guidelines"])
