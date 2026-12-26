from __future__ import annotations

from typing import Any

from backend.mcp_servers.verification_server import compute_cross_modal_score
from backend.schemas.agent import (
    ConflictPair,
    CrossModalScore,
    VerificationResult,
    VerificationStatus,
)
from backend.schemas.case import CaseMetadata, EvidenceItem

# Clinical hierarchy weights for concurrent evidence reconciliation
MODALITY_WEIGHTS: dict[str, float] = {
    "PATHOLOGY": 4.0,
    "CT": 3.5,
    "CXR_LATERAL": 1.8,  # Complementary orthogonal view to PA CXR (peer weight, not overriding PA alone)
    "LAB": 1.8,
    "CXR_PA": 1.8,
    "PRIOR_CXR": 0.0,  # Longitudinal baseline: normal prior confirms interval change, NOT a conflict
}


def _authority_key(ev: EvidenceItem) -> str:
    if ev.modality == "CXR":
        return "CXR_LATERAL" if "lateral" in ev.view.lower() else "CXR_PA"
    return ev.modality


def verify_case_evidence(
    case: CaseMetadata,
    evidence: list[EvidenceItem],
    evidence_image_paths: dict[str, str | None],
    primary_hypothesis: str,
) -> VerificationResult:
    """
    2-Tier Cross-Modal Consistency Engine:
      Tier 1 — BiomedCLIP Relative Margin per visual evidence item
      Tier 2 — Clinical-hierarchy weighted reconciliation across concurrent modalities
               (distinguishing normal historical Prior CXRs from concurrent contradictions)
    """
    if not evidence:
        return VerificationResult(
            status=VerificationStatus.INSUFFICIENT_EVIDENCE,
            primary_hypothesis=primary_hypothesis,
            consistency_score=0.0,
            has_conflict_alert=False,
            missing_modalities=["CXR (PA)"],
            explanation="No imaging or clinical evidence has been retrieved yet.",
        )

    # Check which high-value confirmatory modalities exist in metadata but have not been fetched yet
    fetched_ids = {e.study_id for e in evidence}
    available_unfetched = [s for s in case.studies if s.study_id not in fetched_ids]
    positive_hypothesis = primary_hypothesis or "pulmonary parenchymal lesion or consolidation"
    normal_prompt = "normal clear chest radiograph or normal lung parenchyma without focal lesion"

    # Tier 1: BiomedCLIP relative margin for every visual evidence item
    cm_scores: list[CrossModalScore] = []
    score_by_ev: dict[str, CrossModalScore] = {}
    for ev in evidence:
        if ev.modality in {"CXR", "CT", "PATHOLOGY", "PRIOR_CXR"}:
            pos_prompt = f"{ev.modality} showing {positive_hypothesis}"
            res = compute_cross_modal_score(
                image_path=evidence_image_paths.get(ev.evidence_id),
                positive_prompt=pos_prompt,
                normal_prompt=normal_prompt,
                finding_polarity=ev.finding_polarity,
                modality=ev.modality,
            )
            cms = CrossModalScore(
                evidence_id=ev.evidence_id,
                study_id=ev.study_id,
                modality=f"{ev.modality} ({ev.view})",
                positive_prompt=pos_prompt,
                normal_prompt=normal_prompt,
                positive_similarity=res["positive_similarity"],
                normal_similarity=res["normal_similarity"],
                relative_margin=res["relative_margin"],
                supports_hypothesis=bool(res["supports_hypothesis"]),
            )
            cm_scores.append(cms)
            score_by_ev[ev.evidence_id] = cms

    # Determine whether confirmatory sources are still missing before locking a verdict
    fetched_modalities = {_authority_key(e) for e in evidence}
    missing: list[str] = []
    has_suspicious_pa = any(
        _authority_key(e) == "CXR_PA"
        and (
            e.finding_polarity == "positive"
            or (
                e.finding_polarity == "indeterminate"
                and any(k in case.patient.chief_complaint.lower() for k in ("cough", "dyspnea", "hemoptysis", "fever"))
            )
            or max((e.raw_metrics.get("cxr_probs") or {}).values(), default=0.0) >= 0.55
        )
        for e in evidence
    )
    pa_mentions_nodule = any(
        _authority_key(e) == "CXR_PA"
        and any(k in (e.key_pathology + " " + e.finding_summary).lower() for k in ("nodule", "mass", "spiculated", "malignan"))
        for e in evidence
    )
    # ACR 2-view chest radiograph standard: when a paired Lateral view is available, always inspect it
    # (15-25% of retrocardiac/posterior/effusion findings are obscured on frontal PA alone) while skipping distractors.
    if "CXR_LATERAL" not in fetched_modalities and any(
        s.modality == "CXR" and "lateral" in s.view.lower() for s in available_unfetched
    ):
        missing.append("Lateral CXR")

    if has_suspicious_pa:
        if "PRIOR_CXR" not in fetched_modalities and any(s.modality == "PRIOR_CXR" for s in available_unfetched):
            # Only request Prior CXR if no nodule/CT/pathology workup dominates, or for opacity comparison
            if not pa_mentions_nodule:
                missing.append("Prior CXR")
        if "CT" not in fetched_modalities and any(s.modality == "CT" for s in available_unfetched):
            # Escalate to CT for nodules, hemoptysis/smoker risk, or if lateral is discordant with PA
            lateral_neg = any(_authority_key(e) == "CXR_LATERAL" and e.finding_polarity == "negative" for e in evidence)
            high_risk_ct = pa_mentions_nodule or "hemoptysis" in case.patient.chief_complaint.lower() or lateral_neg
            if high_risk_ct:
                missing.append("Chest CT")
        if "PATHOLOGY" not in fetched_modalities and any(s.modality == "PATHOLOGY" for s in available_unfetched):
            ct_pos = any(e.modality == "CT" and e.finding_polarity == "positive" for e in evidence)
            if ct_pos or pa_mentions_nodule or "hemoptysis" in case.patient.chief_complaint.lower():
                missing.append("Pathology")
        if "LAB" not in fetched_modalities and any(s.modality == "LAB" for s in available_unfetched):
            lateral_or_ct_neg = any(
                _authority_key(e) in {"CXR_LATERAL", "CT"} and e.finding_polarity == "negative"
                for e in evidence
            )
            if lateral_or_ct_neg:
                missing.append("Lab biomarkers")

    if missing:
        return VerificationResult(
            status=VerificationStatus.INSUFFICIENT_EVIDENCE,
            primary_hypothesis=positive_hypothesis,
            consistency_score=0.45,
            has_conflict_alert=False,
            missing_modalities=missing,
            cross_modal_scores=cm_scores,
            explanation=(
                f"Preliminary finding ({positive_hypothesis}) requires confirmatory verification from: "
                + ", ".join(missing)
                + "."
            ),
        )

    # Tier 2: Clinical-hierarchy weighted reconciliation across CONCURRENT evidence (excluding Prior CXR)
    concurrent = [e for e in evidence if e.modality != "PRIOR_CXR"]
    pos_items: list[EvidenceItem] = []
    neg_items: list[EvidenceItem] = []
    pos_weight = 0.0
    neg_weight = 0.0

    for ev in concurrent:
        w = MODALITY_WEIGHTS.get(_authority_key(ev), 1.0)
        cms = score_by_ev.get(ev.evidence_id)
        # Combine structured finding polarity with Tier-1 BiomedCLIP margin
        if ev.finding_polarity == "positive":
            pos_items.append(ev)
            pos_weight += w * (1.1 if (cms and cms.relative_margin > 0) else 0.95)
        elif ev.finding_polarity == "negative":
            neg_items.append(ev)
            neg_weight += w * (1.1 if (cms and cms.relative_margin <= 0) else 0.95)

    # Detect true cross-modal contradiction:
    # Requires EITHER a definitive higher-authority refutation (CT or PATHOLOGY negative)
    # OR >= 2 independent concurrent negative non-PA modalities outweighing positive findings.
    # A single Lateral CXR alone is complementary to PA (e.g., cardiomegaly is assessed on PA) and not a conflict.
    conflict_pairs: list[ConflictPair] = []
    high_authority_negatives = [
        e for e in neg_items if _authority_key(e) in {"CT", "PATHOLOGY", "CXR_LATERAL", "LAB"}
    ]
    has_definitive_negative = any(_authority_key(e) in {"CT", "PATHOLOGY"} for e in high_authority_negatives)
    has_multi_source_refutation = len(high_authority_negatives) >= 2
    if pos_items and (has_definitive_negative or has_multi_source_refutation) and neg_weight >= pos_weight:
        for p in pos_items:
            for n in high_authority_negatives:
                n_margin = score_by_ev.get(n.evidence_id)
                margin_txt = f" (BiomedCLIP margin {n_margin.relative_margin:+.3f})" if n_margin else ""
                conflict_pairs.append(
                    ConflictPair(
                        source_evidence_id=p.evidence_id,
                        target_evidence_id=n.evidence_id,
                        reason=(
                            f"{p.evidence_id} [{p.modality} {p.view}: {p.key_pathology}] is contradicted by "
                            f"{n.evidence_id} [{n.modality} {n.view}: {n.key_pathology}]{margin_txt}."
                        ),
                    )
                )
        total_w = max(pos_weight + neg_weight, 1e-6)
        consistency = round(max(0.05, 1.0 - (neg_weight / total_w) * 0.88), 3)
        return VerificationResult(
            status=VerificationStatus.CONFLICTING,
            primary_hypothesis=positive_hypothesis,
            consistency_score=consistency,
            has_conflict_alert=True,
            missing_modalities=[],
            cross_modal_scores=cm_scores,
            conflict_pairs=conflict_pairs,
            explanation=(
                f"CROSS-MODAL CONFLICT DETECTED: Preliminary {pos_items[0].evidence_id} ({pos_items[0].key_pathology}) "
                f"is refuted by higher-authority concurrent evidence ("
                + ", ".join(f"{n.evidence_id} {n.modality}" for n in high_authority_negatives)
                + "). Possible anatomical superimposition artifact — physician re-review required."
            ),
        )

    # Consensus SUPPORTED
    total_w = max(pos_weight + neg_weight, 1e-6)
    consistency = round(min(0.99, max(pos_weight, neg_weight) / total_w), 3)
    prior_note = ""
    priors = [e for e in evidence if e.modality == "PRIOR_CXR"]
    if priors and priors[0].finding_polarity == "negative" and pos_items:
        prior_note = f" Longitudinal comparison against normal {priors[0].evidence_id} ({priors[0].view}) confirms acute interval onset."

    return VerificationResult(
        status=VerificationStatus.SUPPORTED,
        primary_hypothesis=positive_hypothesis,
        consistency_score=consistency,
        has_conflict_alert=False,
        missing_modalities=[],
        cross_modal_scores=cm_scores,
        conflict_pairs=[],
        explanation=(
            f"Multi-source consensus achieved across {len(concurrent)} concurrent evidence sources "
            f"(consistency score {consistency:.2f}).{prior_note}"
        ),
    )
