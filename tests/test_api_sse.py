from __future__ import annotations

from fastapi.testclient import TestClient

from backend.agent.safety import SafetyManager
from backend.api.main import app

client = TestClient(app)


def test_root_ui_and_health_have_no_legacy_name() -> None:
    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert "radverify" not in r_ui.text.lower()

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert "radverify" not in body["app_name"].lower()
    assert len(body["mcp_servers"]) == 3


def test_sse_stream_and_ct_asset_endpoint() -> None:
    with client.stream("GET", "/api/cases/CASE-002/run/stream") as resp:
        assert resp.status_code == 200
        text = "".join(resp.iter_text())
    assert "event: tool_call" in text
    assert "event: verification" in text
    assert "event: done" in text

    img_resp = client.get("/api/assets/CASE-002/S2_CHEST_CT?slice_index=8&window=mediastinal")
    assert img_resp.status_code == 200
    assert img_resp.headers["content-type"] == "image/png"
    assert img_resp.content.startswith(b"\x89PNG")


def test_approval_gate_and_multilang_pdf_flow() -> None:
    SafetyManager().clear_approval("CASE-003")

    # Run CASE-003 (conflict)
    run_resp = client.post("/api/cases/CASE-003/run")
    assert run_resp.status_code == 200
    assert run_resp.json()["verification"]["status"] == "CONFLICTING"

    # PDF must be locked (403) before doctor sign-off
    locked_resp = client.get("/api/cases/CASE-003/patient-pdf?lang=yue-hk")
    assert locked_resp.status_code == 403

    # Approving conflict case without conflict_resolution_note must return 422
    bad_approve = client.post(
        "/api/cases/CASE-003/approve",
        json={"doctor_name": "Dr. A. Chan", "doctor_license_id": "HKMC-99101"},
    )
    assert bad_approve.status_code == 422

    # Approving with explicit resolution note succeeds
    ok_approve = client.post(
        "/api/cases/CASE-003/approve",
        json={
            "doctor_name": "Dr. A. Chan",
            "doctor_license_id": "HKMC-99101",
            "conflict_resolution_note": "Lateral CXR, CT lung window, and normal CRP/WBC confirm superimposition artifact.",
        },
    )
    assert ok_approve.status_code == 200

    # Download Cantonese (HK) & English PDFs now unlocked
    for lang in ("en", "yue-hk", "bilingual"):
        pdf_resp = client.get(f"/api/cases/CASE-003/patient-pdf?lang={lang}")
        assert pdf_resp.status_code == 200
        assert pdf_resp.headers["content-type"] == "application/pdf"
        assert pdf_resp.content.startswith(b"%PDF")

    audit_resp = client.get("/api/cases/CASE-003/audit")
    assert audit_resp.status_code == 200
    actions = [ev["action"] for ev in audit_resp.json()["events"]]
    assert "PHYSICIAN_APPROVAL_SIGNED" in actions
    assert "PATIENT_PDF_EXPORTED" in actions
