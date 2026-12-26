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


def test_patient_pdf_escapes_xml_special_chars_and_placeholder_name(tmp_path: Path) -> None:
    """Ensure <Name>, <0.05, >8mm, and & never crash ReportLab XML Paragraph parsing."""
    store = CaseStore()
    safety = SafetyManager(audit_dir=tmp_path)
    run_res = run_case_agent("CASE-003", use_cache=False)
    run_res.report.app_name = "<Name>"

    approval = safety.approve_case(
        case_id="CASE-003",
        request=ApprovalRequest(
            doctor_name="Dr. A. Chan & Team",
            doctor_license_id="HKMC-88412",
            clinical_override_impression="No pneumonia; CRP <5 mg/L & WBC <10 x10^9/L",
            patient_instructions_override="Go to ED if SpO2 <94% or Temp >38.5 C",
            conflict_resolution_note="Procalcitonin <0.05 & clear CT (>99% aerated lung) refute PA shadow.",
        ),
        had_conflict_alert=True,
    )
    pdf_bytes = generate_patient_summary_pdf(
        case=store.get_case("CASE-003"),
        run_result=run_res,
        approval=approval,
        language="bilingual",
    )
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1500


def test_pa_positive_with_lateral_negative_alone_is_not_false_conflict() -> None:
    """Complementary 2-view CXR (e.g., cardiomegaly visible on PA only) must NOT trigger cross-modal conflict."""
    from backend.agent.verifier import verify_case_evidence
    from backend.schemas.case import EvidenceItem

    case = CaseStore().get_case("CASE-001")
    # Remove Prior CXR so only PA + Lateral remain
    case = case.model_copy(update={"studies": [s for s in case.studies if s.modality != "PRIOR_CXR"]})
    ev_pa = EvidenceItem(
        evidence_id="E1",
        study_id="S1_PA_CXR",
        modality="CXR",
        view="PA Frontal",
        finding_summary="Enlarged cardiac silhouette (cardiomegaly).",
        finding_polarity="positive",
        key_pathology="Cardiomegaly",
        confidence=0.86,
    )
    ev_lat = EvidenceItem(
        evidence_id="E2",
        study_id="S2_LAT_CXR",
        modality="CXR",
        view="Lateral",
        finding_summary="Clear lung fields on lateral projection.",
        finding_polarity="negative",
        key_pathology="Normal",
        confidence=0.84,
    )
    ver = verify_case_evidence(case, [ev_pa, ev_lat], {}, "Cardiomegaly")
    assert ver.status == VerificationStatus.SUPPORTED
    assert ver.has_conflict_alert is False


def test_medgemma_parser_handles_prose_kv_and_negation_cleanly() -> None:
    """Real MedGemma prose ('heart size appears normal' + 'left upper lobe opacity') & KEY:VALUE outputs parse accurately."""
    from backend.models.medgemma_vlm import _parse_medgemma_output

    prose_pos = (
        "FINDINGS:\n"
        "* **Cardiomediastinal silhouette:** The heart size appears normal. The mediastinum is unremarkable.\n"
        "* **Lung fields:** There is a significant opacity in the left upper lobe, suggestive of consolidation or pneumonia.\n"
        "* **Pleura:** No pleural effusion or pneumothora"
    )
    res_pos = _parse_medgemma_output(prose_pos)
    assert res_pos["finding_polarity"] == "positive"
    assert "**" not in res_pos["finding_summary"]
    assert not res_pos["finding_summary"].endswith("pneumothora")

    kv_out = (
        "FINDINGS: The heart size appears normal. The lung fields show a hazy opacity in the right lower lung field.\n\n"
        "FINDING_SUMMARY: Right lower lung opacity, potentially pneumonia.\n"
        "KEY_PATHOLOGY: Right lower lung opacity\n"
        "FINDING_POLARITY: positive\n"
        "CONFIDENCE: 0.8\n"
        "ROI_BOX: [0.2, 0.3,"
    )
    res_kv = _parse_medgemma_output(kv_out)
    assert res_kv["finding_polarity"] == "positive"
    assert res_kv["key_pathology"] == "Right lower lung opacity"
    assert "ROI_BOX" not in res_kv["finding_summary"]
    assert res_kv["finding_summary"] == "Right lower lung opacity, potentially pneumonia."

    prose_norm = (
        "FINDINGS: The heart size appears normal. The lungs are clear. "
        "No focal consolidation, pleural effusion, or pneumothorax."
    )
    res_norm = _parse_medgemma_output(prose_norm)
    assert res_norm["finding_polarity"] == "negative"
    assert res_norm["key_pathology"] == "Normal"

    # Real MedGemma-1.5 <unused94>thought leak + greedy FINDINGS repetition loop
    thought_leak = (
        "<unused94>thought The user wants me to analyze a chest X-ray and provide a JSON output. "
        "1. Analyze the image: Cardiac silhouette: The heart size appears within normal limits. "
        "Lung fields: There is significant opacity in the left upper lobe, suggestive of consolidation or infiltrate."
    )
    res_th = _parse_medgemma_output(thought_leak)
    assert "<unused94>" not in res_th["finding_summary"]
    assert "user wants" not in res_th["finding_summary"].lower()
    assert res_th["finding_polarity"] == "positive"

    loop_norm = (
        "The heart size is normal. The lungs are clear. There is no pleural effusion or pneumothorax. "
        "The mediastinum is normal. FINDINGS: The heart size is normal. The lungs are clear. "
        "There is no pleural effusion or pneumothorax. FINDINGS: The heart size is normal."
    )
    res_loop = _parse_medgemma_output(loop_norm)
    assert res_loop["finding_polarity"] == "negative"
    assert res_loop["finding_summary"].lower().count("heart size is normal") == 1
    assert "FINDINGS:" not in res_loop["finding_summary"]
