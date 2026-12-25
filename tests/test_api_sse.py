from __future__ import annotations

from fastapi.testclient import TestClient

from backend.agent.safety import SafetyManager
from backend.api.main import app

client = TestClient(app)


def test_root_ui_and_health_have_no_legacy_name() -> None:
    r_ui = client.get("/")
    assert r_ui.status_code == 200
    assert "radverify" not in r_ui.text.lower()
    assert "/static/js/app.js" in r_ui.text

    for asset in ("/static/css/base.css", "/static/css/workstation.css", "/static/js/app.js", "/static/js/viewer.js"):
        r_asset = client.get(asset)
        assert r_asset.status_code == 200
        assert "radverify" not in r_asset.text.lower()
        if asset.endswith(".js"):
            assert "javascript" in r_asset.headers["content-type"]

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


def test_editable_draft_override_chat_warmup_and_vram_release() -> None:
    SafetyManager().clear_approval("CASE-001")
    run_resp = client.post("/api/cases/CASE-001/run")
    assert run_resp.status_code == 200

    # Contextual follow-up Q&A grounded in case evidence
    chat_resp = client.post(
        "/api/cases/CASE-001/chat",
        json={"question": "Why did the system reach this verification verdict?"},
    )
    assert chat_resp.status_code == 200
    chat_body = chat_resp.json()
    assert len(chat_body["answer"]) > 10
    assert "E1" in chat_body["cited_evidence_ids"]

    # Physician edits final impression & patient instructions before sign-off
    approve_resp = client.post(
        "/api/cases/CASE-001/approve",
        json={
            "doctor_name": "Dr. M. Ho",
            "doctor_license_id": "HKMC-77210",
            "clinical_override_impression": "Mild right lower lobe community-acquired pneumonia; outpatient antibiotics.",
            "patient_instructions_override": "Take amoxicillin-clavulanate for 7 days and repeat chest X-ray in 6 weeks.",
        },
    )
    assert approve_resp.status_code == 200
    rec = approve_resp.json()
    assert rec["ai_draft_diagnosis"] is not None
    assert rec["clinical_override_impression"].startswith("Mild right lower lobe")
    assert rec["patient_instructions_override"].startswith("Take amoxicillin")

    # Export edited bilingual PDF
    pdf_resp = client.get("/api/cases/CASE-001/patient-pdf?lang=bilingual")
    assert pdf_resp.status_code == 200
    assert pdf_resp.content.startswith(b"%PDF")

    # Audit log keeps BOTH original AI draft & physician edits + follow-up Q&A
    audit_events = client.get("/api/cases/CASE-001/audit").json()["events"]
    assert any(ev["action"] == "PHYSICIAN_FOLLOWUP_QA" for ev in audit_events)
    sign_events = [ev for ev in audit_events if ev["action"] == "PHYSICIAN_APPROVAL_SIGNED"]
    assert sign_events[-1]["details"]["physician_edited_draft"] is True
    assert sign_events[-1]["details"]["ai_draft_diagnosis"] is not None

    # Warmup & explicit VRAM release endpoints
    assert client.post("/api/warmup").status_code == 200
    rel = client.post("/api/vram/release?include_ollama=false")
    assert rel.status_code == 200
    assert rel.json()["status"]["loaded_models"] == {}
