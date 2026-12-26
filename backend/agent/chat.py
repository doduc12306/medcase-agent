from __future__ import annotations

import json
import re
from typing import Any

from backend.agent.graph import _call_orchestrator_llm, _compact_evidence_for_llm
from backend.config import get_settings
from backend.schemas.agent import CaseRunResult
from backend.schemas.case import CaseMetadata
from backend.schemas.safety import CaseChatResponse

CHAT_SYSTEM_PROMPT = """You are a clinical thoracic decision-support assistant answering a reviewing physician's follow-up question.
Rules:
1. Reply directly to the physician's question in the same language they used (English, Cantonese, or Vietnamese).
2. Base ALL clinical claims strictly on the provided patient history, retrieved evidence [E1], [E2], ..., verification verdict, and guidelines. NEVER invent unretrieved findings or modalities.
3. Cite exact evidence tags like [E1], [E2] inline whenever referencing clinical findings.
4. Keep the answer concise (2-4 sentences).
5. Prefer valid JSON: {"answer": "...", "cited_evidence_ids": ["E1", ...]}.
"""


def _deterministic_grounded_answer(
    case: CaseMetadata,
    run_result: CaseRunResult,
    question: str,
) -> tuple[str, list[str]]:
    q = question.lower()
    ev_list = run_result.evidence
    v = run_result.verification

    if q.startswith("revise the "):
        cited = [e.evidence_id for e in ev_list]
        tags = " ".join(f"[{i}]" for i in cited)
        if "impression" in q:
            if v.has_conflict_alert:
                return (
                    f"Indeterminate frontal chest radiograph shadow refuted by concordant negative follow-up studies ({tags}). "
                    "No acute pneumonia confirmed; recommend clinical correlation and routine follow-up.",
                    cited,
                )
            return (
                f"{run_result.report.primary_diagnosis} ({v.status.value.lower()}, consistency {v.consistency_score:.2f}; {tags}). "
                "Recommend physician correlation and guideline-aligned follow-up.",
                cited,
            )
        if "instruction" in q:
            if v.has_conflict_alert:
                return (
                    "Follow-up imaging and lab tests showed no lung infection. Continue routine care as advised by your doctor "
                    "and seek prompt attention if fever, chest pain, or shortness of breath develops.",
                    cited,
                )
            return (
                "Follow your physician's treatment plan, attend your scheduled follow-up visit, "
                "and go to the Emergency Department urgently if shortness of breath, chest pain, high fever, or hemoptysis worsens.",
                cited,
            )
        return (
            f"Concise evidence summary ({tags}): {run_result.report.primary_diagnosis}. {v.explanation}",
            cited,
        )

    if any(k in q for k in ("conflict", "disagree", "mismatch", "flag", "alert", "why", "verdict")):
        if v.has_conflict_alert and v.conflict_pairs:
            cited = list(
                dict.fromkeys(
                    [p.source_evidence_id for p in v.conflict_pairs]
                    + [p.target_evidence_id for p in v.conflict_pairs]
                )
            )
            reasons = " ".join(p.reason for p in v.conflict_pairs[:3])
            return (
                f"Conflict alert was triggered ({v.status.value}, consistency {v.consistency_score:.2f}): {reasons} "
                "Higher-authority concurrent studies refute the initial frontal radiograph suspicion.",
                cited,
            )
        cited = [e.evidence_id for e in ev_list]
        return (
            f"Verdict is {v.status.value} (consistency {v.consistency_score:.2f}): {v.explanation} "
            f"Grounded across {', '.join('[' + i + ']' for i in cited)}.",
            cited,
        )

    if any(k in q for k in ("guideline", "fleischner", "acr", "rsna", "recommend", "next")):
        refs = run_result.report.guideline_references
        cited = [e.evidence_id for e in ev_list[-2:]]
        if refs:
            return (
                f"Applicable clinical guideline(s): {'; '.join(refs)}. "
                f"Supported by retrieved findings {', '.join('[' + i + ']' for i in cited)}.",
                cited,
            )
        return (
            f"No external guideline override triggered; correlate {', '.join('[' + i + ']' for i in cited)} "
            "with clinical exam and document physician sign-off.",
            cited,
        )

    if any(k in q for k in ("ct", "window", "mediastin", "nodule", "slice")):
        ct_evs = [e for e in ev_list if e.modality == "CT"]
        if ct_evs:
            e = ct_evs[0]
            return (f"[{e.evidence_id}] {e.view}: {e.finding_summary}", [e.evidence_id])
        return ("Chest CT was not fetched for this case based on selective retrieval criteria.", [])

    if any(k in q for k in ("patholog", "biopsy", "histolog", "lab", "blood", "wbc", "crp")):
        pl_evs = [e for e in ev_list if e.modality in {"PATHOLOGY", "LAB"}]
        if pl_evs:
            e = pl_evs[0]
            return (f"[{e.evidence_id}] {e.modality} ({e.view}): {e.finding_summary}", [e.evidence_id])
        return ("No pathology or lab evidence was required/retrieved for this case.", [])

    if any(k in q for k in ("prior", "old", "compar", "longitudinal", "new")):
        priors = [e for e in ev_list if e.modality == "PRIOR_CXR"]
        if priors:
            p = priors[0]
            return (f"[{p.evidence_id}] {p.view}: {p.finding_summary}", [p.evidence_id])

    cited = [e.evidence_id for e in ev_list]
    return (
        f"Summary for {case.case_id} ({v.status.value}): {run_result.report.primary_diagnosis}. "
        + " ".join(f"[{e.evidence_id}] {e.finding_summary}" for e in ev_list[:2]),
        cited,
    )


def _call_chat_llm_text(system_prompt: str, user_prompt: str) -> tuple[str | None, list[str]]:
    """Call Orchestrator LLM for free-form physician Q&A, accepting either JSON or clean plain text."""
    settings = get_settings()
    if not settings.use_remote_llm:
        return None, []

    # Try structured JSON path first
    llm_out = _call_orchestrator_llm(system_prompt, user_prompt)
    if llm_out and llm_out.get("answer"):
        ans = str(llm_out["answer"]).strip()
        raw_ids = llm_out.get("cited_evidence_ids") or re.findall(r"\[(E\d+)\]", ans)
        return ans, list(raw_ids)

    # Fallback: plain-text Ollama chat call in case the model replied directly without JSON braces
    try:
        import httpx

        base = settings.llm_base_url.rstrip("/")
        if ("11434" in base) or (settings.llm_api_key.lower() == "ollama"):
            ollama_root = base[:-3] if base.endswith("/v1") else base
            resp = httpx.post(
                f"{ollama_root}/api/chat",
                json={
                    "model": settings.llm_model,
                    "messages": [
                        {"role": "system", "content": system_prompt.replace('5. Prefer valid JSON: {"answer": "...", "cited_evidence_ids": ["E1", ...]}.', "5. Reply in clear, concise plain text.")},
                        {"role": "user", "content": user_prompt},
                    ],
                    "stream": False,
                    "think": False,
                    "keep_alive": "30m",
                    "options": {"temperature": 0.2, "num_ctx": 4096, "num_predict": 240},
                },
                timeout=httpx.Timeout(connect=2.0, read=30.0, write=5.0, pool=2.0),
            )
            resp.raise_for_status()
            txt = re.sub(r"<think>.*?</think>", "", resp.json().get("message", {}).get("content", "") or "", flags=re.DOTALL).strip()
            if txt:
                return txt, re.findall(r"\[(E\d+)\]", txt)
    except Exception:
        pass
    return None, []


def answer_case_question(
    case: CaseMetadata,
    run_result: CaseRunResult,
    question: str,
) -> CaseChatResponse:
    settings = get_settings()
    valid_ids = {e.evidence_id for e in run_result.evidence}

    if settings.use_remote_llm:
        context: dict[str, Any] = {
            "case_id": case.case_id,
            "patient": case.patient.model_dump(),
            "report_draft": {
                "primary_diagnosis": run_result.report.primary_diagnosis,
                "differential_diagnoses": run_result.report.differential_diagnoses,
                "clinical_summary": run_result.report.clinical_summary,
            },
            "selective_retrieval": {
                "fetched_studies": run_result.fetched_study_ids,
                "skipped_studies": run_result.skipped_study_ids,
                "token_savings_pct": run_result.telemetry.estimated_token_savings_pct,
            },
            "verification": {
                "status": run_result.verification.status.value,
                "consistency_score": run_result.verification.consistency_score,
                "explanation": run_result.verification.explanation,
                "conflict_pairs": [p.model_dump() for p in run_result.verification.conflict_pairs],
            },
            "evidence": _compact_evidence_for_llm(run_result.evidence, run_result.verification),
            "guidelines": run_result.report.guideline_references,
            "physician_question": question,
        }
        ans, raw_ids = _call_chat_llm_text(CHAT_SYSTEM_PROMPT, json.dumps(context, ensure_ascii=False))
        if ans:
            cited = [eid for eid in dict.fromkeys(raw_ids) if eid in valid_ids]
            return CaseChatResponse(
                case_id=case.case_id,
                question=question,
                answer=ans,
                cited_evidence_ids=cited,
                backend=settings.llm_model,
            )

    ans, cited = _deterministic_grounded_answer(case, run_result, question)
    return CaseChatResponse(
        case_id=case.case_id,
        question=question,
        answer=ans,
        cited_evidence_ids=cited,
        backend="grounded-fallback" if settings.use_remote_llm else "mock-grounded",
    )
