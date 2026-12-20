from __future__ import annotations

from pathlib import Path

import pytest

from backend.agent.graph import run_case_agent
from backend.agent.safety import SafetyManager, check_phi_deidentified
from backend.schemas.agent import VerificationStatus
from backend.schemas.safety import ApprovalRequest
from backend.services.case_store import CaseStore
from backend.services.pdf_exporter import generate_patient_summary_pdf


def test_pdpo_phi_checker_detects_hkid_and_passes_clean_case() -> None:
    store = CaseStore()
    case = store.get_case("CASE-001")
    assert check_phi_deidentified(case).passed is True

    dirty = case.model_copy(deep=True)
    dirty.patient.history_of_present_illness += " HKID A123456(7) contact 9123-4567"
    res = check_phi_deidentified(dirty)
    assert res.passed is False
    assert "HKID" in res.detected_patterns
    assert "PHONE" in res.detected_patterns


def test_conflict_case_requires_mandatory_resolution_note(tmp_path: Path) -> None:
    safety = SafetyManager(audit_dir=tmp_path)

    # Locked prior to approval
    with pytest.raises(PermissionError):
        safety.require_approved("CASE-003")

    # Missing resolution note must be rejected when conflict alert is active
    with pytest.raises(ValueError):
        safety.approve_case(
            case_id="CASE-003",
            request=ApprovalRequest(doctor_name="Dr. K. Wong", conflict_resolution_note="   "),
            had_conflict_alert=True,
        )

    # Providing resolution note unlocks approval and writes audit record
    rec = safety.approve_case(
        case_id="CASE-003",
        request=ApprovalRequest(
            doctor_name="Dr. K. Wong",
            doctor_license_id="HKMC-55102",
            conflict_resolution_note="Confirmed anatomical superimposition artifact on lateral and CT; no pneumonia.",
        ),
        had_conflict_alert=True,
    )
    assert rec.approved is True
    assert safety.require_approved("CASE-003").doctor_name == "Dr. K. Wong"
    assert len(safety.get_audit_trail("CASE-003")) == 1


@pytest.mark.parametrize("lang", ["en", "yue-hk", "bilingual"])
def test_patient_pdf_export_all_languages(tmp_path: Path, lang: str) -> None:
    store = CaseStore()
    safety = SafetyManager(audit_dir=tmp_path)
    run_res = run_case_agent("CASE-001", use_cache=False)
    assert run_res.verification.status == VerificationStatus.SUPPORTED

    approval = safety.approve_case(
        case_id="CASE-001",
        request=ApprovalRequest(doctor_name="Dr. L. Lam", doctor_license_id="HKMC-10293"),
        had_conflict_alert=False,
    )
    pdf_bytes = generate_patient_summary_pdf(
        case=store.get_case("CASE-001"),
        run_result=run_res,
        approval=approval,
        language=lang,  # type: ignore[arg-type]
    )
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1500
