from __future__ import annotations

from backend.agent.graph import run_case_agent
from backend.schemas.agent import VerificationStatus


def test_case_001_multiview_longitudinal_supported() -> None:
    res = run_case_agent("CASE-001", use_cache=False)
    assert res.verification.status == VerificationStatus.SUPPORTED
    assert res.verification.has_conflict_alert is False
    # Selective retrieval: fetches PA + Lateral + Prior (3/6), skips 3 distractors
    assert res.telemetry.studies_total == 6
    assert res.telemetry.studies_fetched == 3
    assert res.telemetry.studies_skipped == 3
    assert res.telemetry.estimated_token_savings_pct > 20.0
    assert any(ev.roi is not None for ev in res.evidence)


def test_case_002_multimodal_cxr_ct_pathology_supported() -> None:
    res = run_case_agent("CASE-002", use_cache=False)
    assert res.verification.status == VerificationStatus.SUPPORTED
    assert res.verification.has_conflict_alert is False
    assert res.telemetry.studies_fetched == 3
    modalities = {ev.modality for ev in res.evidence}
    assert modalities == {"CXR", "CT", "PATHOLOGY"}
    ct_ev = next(ev for ev in res.evidence if ev.modality == "CT")
    assert ct_ev.roi is not None
    assert len(ct_ev.roi.contour) > 0
    assert len(res.report.guideline_references) >= 1


def test_case_003_cross_modal_conflict_triggers_safety_alert() -> None:
    res = run_case_agent("CASE-003", use_cache=False)
    assert res.verification.status == VerificationStatus.CONFLICTING
    assert res.verification.has_conflict_alert is True
    assert len(res.verification.conflict_pairs) >= 2
    assert res.telemetry.studies_fetched == 4
    assert res.telemetry.studies_skipped == 2
    assert res.report.conflict_banner_message is not None
    assert "CONFLICT" in res.report.conflict_banner_message.upper()


def test_replay_cache_roundtrip() -> None:
    live = run_case_agent("CASE-001", use_cache=False)
    cached = run_case_agent("CASE-001", use_cache=True)
    assert cached.telemetry.from_replay_cache is True
    assert cached.case_id == live.case_id
    assert cached.verification.status == live.verification.status


def test_reporter_has_zero_ground_truth_leakage(monkeypatch) -> None:
    """Clearing case.ground_truth must not alter diagnostic synthesis."""
    from backend.services.case_store import CaseStore

    orig_get_case = CaseStore.get_case

    def _stripped_case(self, case_id: str):
        c = orig_get_case(self, case_id)
        return c.model_copy(update={"ground_truth": {}})

    monkeypatch.setattr(CaseStore, "get_case", _stripped_case)
    res_1 = run_case_agent("CASE-001", use_cache=False)
    res_2 = run_case_agent("CASE-002", use_cache=False)
    assert res_1.verification.status == VerificationStatus.SUPPORTED
    assert len(res_1.report.primary_diagnosis) > 10
    assert res_2.verification.status == VerificationStatus.SUPPORTED
    assert "adenocarcinoma" in res_2.report.primary_diagnosis.lower() or "carcinoma" in res_2.report.primary_diagnosis.lower()
