from __future__ import annotations

import json
import logging
import time
from typing import Any, Callable

from langgraph.graph import END, StateGraph

from backend.agent.prompts import PLANNER_SYSTEM_PROMPT, REPORTER_SYSTEM_PROMPT
from backend.agent.safety import SafetyManager, check_phi_deidentified
from backend.agent.state import CaseDiagnosisState
from backend.agent.verifier import verify_case_evidence
from backend.config import get_settings
from backend.mcp_servers import retrieval_server, verification_server, vision_server
from backend.models.base import get_vram_manager
from backend.schemas.agent import (
    AgentStepEvent,
    CaseRunResult,
    DiagnosticReport,
    ReportCitation,
    ToolCallRecord,
    VerificationStatus,
)
from backend.schemas.case import CaseMetadata, EvidenceItem, ROIBox
from backend.services.case_store import CaseStore
from backend.services.telemetry import compute_telemetry

logger = logging.getLogger(__name__)

# Fast circuit-breaker for local Ollama health so unreachable Ollama never stalls 30s per step
_OLLAMA_DOWN_UNTIL: float = 0.0


def _emit(state: CaseDiagnosisState, event: AgentStepEvent) -> None:
    sink = state.get("event_sink")
    if sink is not None:
        sink(event)


def _call_orchestrator_llm(system_prompt: str, user_prompt: str) -> dict[str, Any] | None:
    """
    Optional Orchestrator LLM call used in colab / local-gpu / hybrid modes.
    Uses native Ollama `/api/chat` with `think: false` and `num_ctx: 4096` when talking to Ollama
    (prevents slow 30s Qwen3 thinking & huge 40k KV-cache allocations), and OpenAI-compatible
    API otherwise (Gemini / OpenAI / vLLM).
    """
    global _OLLAMA_DOWN_UNTIL
    settings = get_settings()
    if not settings.use_remote_llm:
        return None
    try:
        import re
        import httpx

        base = settings.llm_base_url.rstrip("/")
        is_ollama = ("11434" in base) or (settings.llm_api_key.lower() == "ollama")

        if is_ollama:
            now = time.monotonic()
            if now < _OLLAMA_DOWN_UNTIL:
                return None
            ollama_root = base[:-3] if base.endswith("/v1") else base
            try:
                resp = httpx.post(
                    f"{ollama_root}/api/chat",
                    json={
                        "model": settings.llm_model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "stream": False,
                        "think": False,
                        "keep_alive": "30m",
                        "options": {"temperature": 0.1, "num_ctx": 4096, "num_predict": 240},
                    },
                    timeout=httpx.Timeout(connect=2.0, read=30.0, write=5.0, pool=2.0),
                )
                resp.raise_for_status()
            except Exception:
                # Cool down for 45s on timeout/connection error instead of burning 30s on every node
                _OLLAMA_DOWN_UNTIL = time.monotonic() + 45.0
                raise
            content = resp.json().get("message", {}).get("content", "") or ""
        else:
            from openai import OpenAI

            client = OpenAI(base_url=settings.llm_base_url, api_key=settings.llm_api_key, timeout=30.0)
            is_qwen3 = "qwen3" in settings.llm_model.lower()
            effective_user = f"/no_think\n{user_prompt}" if is_qwen3 else user_prompt
            resp = client.chat.completions.create(
                model=settings.llm_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": effective_user},
                ],
                temperature=0.1,
                max_tokens=360,
            )
            content = resp.choices[0].message.content or ""

        # Strip any residual <think>...</think> blocks emitted by reasoning models
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
        start = content.find("{")
        end = content.rfind("}")
        if start != -1 and end > start:
            return json.loads(content[start : end + 1])
    except Exception as exc:
        logger.info("LLM orchestrator unavailable (%s); using deterministic clinical policy", exc)
    return None


def _select_next_actions_policy(
    case: CaseMetadata,
    fetched_ids: list[str],
    evidence: list[EvidenceItem],
    missing_modalities: list[str],
) -> tuple[list[dict[str, Any]], str | None, str]:
    """
    Deterministic clinical policy (also acts as safe fallback if local LLM fails):
      Step 1: Always inspect PA CXR first (minimum invasive first-line study).
      Step 2+: Selectively fetch ONLY confirmatory studies requested by Verifier/findings
               while leaving unrelated distractors untouched.
    """
    unfetched = [s for s in case.studies if s.study_id not in fetched_ids]
    actions: list[dict[str, Any]] = []
    guideline_query: str | None = None

    if not evidence:
        pa = next(
            (s for s in unfetched if s.modality == "CXR" and "lateral" not in s.view.lower()),
            unfetched[0] if unfetched else None,
        )
        if pa is not None:
            actions.append({"study_id": pa.study_id, "modality": pa.modality})
        return actions, None, "Start with first-line frontal PA chest radiograph before opening additional studies."

    # Decide follow-up studies selectively based on Verifier's missing_modalities
    missing_lower = " ".join(missing_modalities).lower()
    pa_ev = next((e for e in evidence if e.modality == "CXR" and "lateral" not in e.view.lower()), None)
    pa_text = ((pa_ev.key_pathology + " " + pa_ev.finding_summary) if pa_ev else "").lower()

    if "nodule" in pa_text or "mass" in pa_text or "hemoptysis" in case.patient.chief_complaint.lower():
        guideline_query = f"pulmonary nodule smoker hemoptysis {case.patient.chief_complaint}"
    elif "lateral" in missing_lower or "prior" in missing_lower:
        guideline_query = "frontal lateral chest radiograph prior opacity pneumonia consolidation"

    if "lateral" in missing_lower:
        lat = next((s for s in unfetched if s.modality == "CXR" and "lateral" in s.view.lower()), None)
        if lat:
            actions.append({"study_id": lat.study_id, "modality": lat.modality})

    if "prior" in missing_lower:
        prior = next((s for s in unfetched if s.modality == "PRIOR_CXR"), None)
        if prior:
            actions.append({"study_id": prior.study_id, "modality": prior.modality})

    if "ct" in missing_lower:
        ct = next((s for s in unfetched if s.modality == "CT"), None)
        if ct:
            # Fetch lung window first; for nodule/mass also inspect mediastinal window
            windows = ["lung", "mediastinal"] if ("nodule" in pa_text or "mass" in pa_text) else ["lung"]
            actions.append({"study_id": ct.study_id, "modality": ct.modality, "windows": windows})

    if "pathology" in missing_lower:
        patho = next((s for s in unfetched if s.modality == "PATHOLOGY"), None)
        if patho:
            actions.append({"study_id": patho.study_id, "modality": patho.modality})

    if "lab" in missing_lower:
        lab = next((s for s in unfetched if s.modality == "LAB"), None)
        if lab:
            actions.append({"study_id": lab.study_id, "modality": lab.modality})

    # Limit to at most 2 new studies per loop iteration for incremental on-demand control
    actions = actions[:2]
    rationale = (
        f"Selective escalation for {', '.join(a['study_id'] for a in actions)} "
        f"to cross-verify preliminary findings ({', '.join(missing_modalities)})."
        if actions
        else "All clinically necessary confirmatory evidence has been retrieved."
    )
    return actions, guideline_query, rationale


def _compact_evidence_for_llm(evidence: list[EvidenceItem], verification: Any | None = None) -> list[dict[str, Any]]:
    """Build compact, noise-free structured evidence from all 4 sub-models (no 24-point contours or URLs)."""
    bm_by_ev = {
        sc.evidence_id: {"margin": sc.relative_margin, "supports": sc.supports_hypothesis}
        for sc in (verification.cross_modal_scores if verification else [])
    }
    items: list[dict[str, Any]] = []
    for e in evidence:
        row: dict[str, Any] = {
            "id": e.evidence_id,
            "study_id": e.study_id,
            "modality": e.modality,
            "view": e.view,
            "key_pathology": e.key_pathology,
            "polarity": e.finding_polarity,
            "confidence": e.confidence,
            "finding": e.finding_summary,
        }
        cxr_probs = (e.raw_metrics or {}).get("cxr_probs") or {}
        if cxr_probs:
            row["cxr_top_findings"] = dict(list(cxr_probs.items())[:3])
        if e.roi is not None:
            row["roi"] = {
                "label": e.roi.label,
                "box": [e.roi.ymin, e.roi.xmin, e.roi.ymax, e.roi.xmax],
            }
        if e.evidence_id in bm_by_ev:
            row["biomedclip"] = bm_by_ev[e.evidence_id]
        lab_vals = (e.raw_metrics or {}).get("values") or {}
        if lab_vals:
            row["lab_values"] = lab_vals
        items.append(row)
    return items


def planner_node(state: CaseDiagnosisState) -> CaseDiagnosisState:
    step = state.get("step", 0) + 1
    case = state["case"]
    tool_calls = list(state.get("tool_calls", []))
    fetched_ids = list(state.get("fetched_study_ids", []))
    evidence = list(state.get("evidence", []))
    guideline_hits = list(state.get("guideline_hits", []))
    study_index = state.get("study_index", [])

    # Step 1: Always invoke metadata-only list_patient_studies first
    if not study_index:
        t0 = time.perf_counter()
        listing = retrieval_server.list_patient_studies(case.case_id)
        dt = (time.perf_counter() - t0) * 1000.0
        study_index = listing["studies"]
        tc = ToolCallRecord(
            step=step,
            server="retrieval",
            tool_name="list_patient_studies",
            arguments={"case_id": case.case_id},
            summary=f"Listed {listing['total_studies']} available studies (metadata only; 0 pixels loaded).",
            latency_ms=round(dt, 1),
            estimated_tokens=140,
        )
        tool_calls.append(tc)
        _emit(
            state,
            AgentStepEvent(
                event_type="tool_call",
                step=step,
                node="planner",
                message=tc.summary,
                payload=tc.model_dump(),
            ),
        )

    missing = state["verification"].missing_modalities if state.get("verification") else []
    actions, guideline_query, rationale = _select_next_actions_policy(case, fetched_ids, evidence, missing)

    # Consult live Orchestrator LLM on escalation steps (Step 2+) once Step 1 PA evidence exists.
    # Step 1 always deterministically opens first-line PA CXR (saves 1 LLM round-trip & prevents premature CT/Pathology).
    # Guardrail: LLM may select/prioritize only among clinically eligible thoracic studies and preserves CT window plans.
    eligible_ids = {
        s.study_id
        for s in case.studies
        if s.study_id not in fetched_ids
        and s.modality in {"CXR", "PRIOR_CXR", "CT", "PATHOLOGY", "LAB"}
        and not any(k in (s.view + " " + s.description).lower() for k in ("foot", "ankle", "knee", "wrist", "hand", "orthopedic"))
    }
    if get_settings().use_remote_llm and evidence and eligible_ids and actions:
        llm_prompt = json.dumps(
            {
                "patient": case.patient.model_dump(),
                "available_unfetched_studies": [s for s in study_index if s["study_id"] in eligible_ids],
                "current_evidence": _compact_evidence_for_llm(evidence, state.get("verification")),
                "verifier_missing": missing,
                "policy_suggested_ids": [a["study_id"] for a in actions],
            },
            indent=2,
        )
        llm_plan = _call_orchestrator_llm(PLANNER_SYSTEM_PROMPT, llm_prompt)
        if llm_plan and isinstance(llm_plan.get("study_ids"), list):
            valid_ids = [sid for sid in llm_plan["study_ids"] if sid in eligible_ids][:2]
            if valid_ids:
                by_id = {s.study_id: s for s in case.studies}
                policy_windows = {a["study_id"]: a.get("windows") for a in actions if a.get("windows")}
                merged: list[dict[str, Any]] = []
                for sid in valid_ids:
                    item: dict[str, Any] = {"study_id": sid, "modality": by_id[sid].modality}
                    if sid in policy_windows:
                        item["windows"] = policy_windows[sid]
                    merged.append(item)
                actions = merged
                rationale = str(llm_plan.get("rationale") or rationale)
                if llm_plan.get("query_guideline"):
                    guideline_query = str(llm_plan["query_guideline"])

    if guideline_query and not guideline_hits:
        t0 = time.perf_counter()
        g_res = verification_server.query_clinical_guideline(guideline_query, top_k=2)
        dt = (time.perf_counter() - t0) * 1000.0
        guideline_hits = g_res["guidelines"]
        tc = ToolCallRecord(
            step=step,
            server="verification",
            tool_name="query_clinical_guideline",
            arguments={"clinical_query": guideline_query},
            summary=f"Retrieved {len(guideline_hits)} clinical guideline match(es): "
            + ", ".join(g["id"] for g in guideline_hits),
            latency_ms=round(dt, 1),
            estimated_tokens=160,
        )
        tool_calls.append(tc)
        _emit(
            state,
            AgentStepEvent(
                event_type="tool_call",
                step=step,
                node="planner",
                message=tc.summary,
                payload=tc.model_dump(),
            ),
        )

    _emit(
        state,
        AgentStepEvent(
            event_type="step",
            step=step,
            node="planner",
            message=rationale,
            payload={"planned_actions": actions},
        ),
    )

    return {
        **state,
        "step": step,
        "study_index": study_index,
        "planned_actions": actions,
        "guideline_hits": guideline_hits,
        "tool_calls": tool_calls,
    }


def executor_node(state: CaseDiagnosisState) -> CaseDiagnosisState:
    step = state["step"]
    case = state["case"]
    actions = state.get("planned_actions", [])
    fetched_ids = list(state.get("fetched_study_ids", []))
    evidence = list(state.get("evidence", []))
    evidence_paths = dict(state.get("evidence_image_paths", {}))
    tool_calls = list(state.get("tool_calls", []))
    primary_hypothesis = state.get("primary_hypothesis", "")

    for action in actions:
        study_id = action["study_id"]
        modality = action["modality"]
        if study_id in fetched_ids:
            continue
        fetched_ids.append(study_id)
        ev_id = f"E{len(evidence) + 1}"

        if modality in {"CXR", "PRIOR_CXR"}:
            t0 = time.perf_counter()
            fetched = retrieval_server.fetch_imaging_view(case.case_id, study_id)
            dt = (time.perf_counter() - t0) * 1000.0
            tc_fetch = ToolCallRecord(
                step=step,
                server="retrieval",
                tool_name="fetch_imaging_view",
                arguments={"case_id": case.case_id, "study_id": study_id},
                summary=f"Fetched {fetched['modality']} ({fetched['view']}).",
                latency_ms=round(dt, 1),
                estimated_tokens=320,
            )
            tool_calls.append(tc_fetch)
            _emit(state, AgentStepEvent(event_type="tool_call", step=step, node="executor", message=tc_fetch.summary, payload=tc_fetch.model_dump()))

            # 1) Frontal PA/AP CXR Classifier + Grad-CAM (TorchXRayVision DenseNet-121 is trained on frontal views;
            # skip on Lateral views to prevent out-of-domain false positives and rely on multi-view MedGemma VLM)
            is_lateral = "lateral" in fetched["view"].lower()
            cxr_res: dict[str, Any] | None = None
            if not is_lateral:
                t0 = time.perf_counter()
                cxr_res = vision_server.analyze_cxr(case.case_id, study_id)
                dt = (time.perf_counter() - t0) * 1000.0
                tc_cxr = ToolCallRecord(
                    step=step,
                    server="vision",
                    tool_name="analyze_cxr",
                    arguments={"case_id": case.case_id, "study_id": study_id},
                    summary=f"CXR classifier: {cxr_res['primary_pathology']} (conf {cxr_res['confidence']:.2f}, polarity={cxr_res['finding_polarity']}).",
                    latency_ms=round(dt, 1),
                    estimated_tokens=180,
                )
                tool_calls.append(tc_cxr)
                _emit(state, AgentStepEvent(event_type="tool_call", step=step, node="executor", message=tc_cxr.summary, payload=tc_cxr.model_dump()))

            # 2) Specialist MedGemma VLM (multi-view: Frontal PA, Lateral, Prior PA)
            t0 = time.perf_counter()
            vlm_res = vision_server.analyze_medical_image(
                case_id=case.case_id,
                study_id=study_id,
                modality=modality,
                clinical_question=f"Evaluate {fetched['view']} radiograph for {case.patient.chief_complaint}",
                image_path=fetched["image_path"],
            )
            dt = (time.perf_counter() - t0) * 1000.0
            tc_vlm = ToolCallRecord(
                step=step,
                server="vision",
                tool_name="analyze_medical_image",
                arguments={"case_id": case.case_id, "study_id": study_id, "modality": modality},
                summary=f"MedGemma ({fetched['view']}): {vlm_res['finding_summary'][:120]}",
                latency_ms=round(dt, 1),
                estimated_tokens=420,
            )
            tool_calls.append(tc_vlm)
            _emit(state, AgentStepEvent(event_type="tool_call", step=step, node="executor", message=tc_vlm.summary, payload=tc_vlm.model_dump()))

            # 3) MedSAM ROI Segmentation if positive/seed box present
            seed_box = (cxr_res.get("seed_roi") if cxr_res else None) or vlm_res.get("proposed_roi")
            roi_obj: ROIBox | None = None
            if seed_box:
                t0 = time.perf_counter()
                seg_res = vision_server.segment_lesion_roi(
                    case_id=case.case_id,
                    study_id=study_id,
                    modality=modality,
                    image_path=fetched["image_path"],
                    seed_box=seed_box,
                    label=vlm_res.get("key_pathology") or (cxr_res["primary_pathology"] if cxr_res else "Finding"),
                )
                dt = (time.perf_counter() - t0) * 1000.0
                if seg_res.get("roi"):
                    roi_obj = ROIBox(**seg_res["roi"])
                tc_seg = ToolCallRecord(
                    step=step,
                    server="vision",
                    tool_name="segment_lesion_roi",
                    arguments={"case_id": case.case_id, "study_id": study_id, "modality": modality},
                    summary=f"MedSAM localized lesion contour (area_ratio={seg_res['area_ratio']:.3f}).",
                    latency_ms=round(dt, 1),
                    estimated_tokens=110,
                )
                tool_calls.append(tc_seg)
                _emit(state, AgentStepEvent(event_type="tool_call", step=step, node="executor", message=tc_seg.summary, payload=tc_seg.model_dump()))

            # Combine MedGemma VLM with in-domain frontal TorchXRayVision DenseNet-121 (frontal PA only)
            vlm_pol = vlm_res["finding_polarity"]
            if cxr_res is not None:
                cxr_pol = cxr_res["finding_polarity"]
                cxr_top_prob = max((cxr_res.get("top_findings") or {}).values(), default=0.0)
                if vlm_pol == "positive":
                    polarity = "positive"
                    key_path = vlm_res["key_pathology"] or cxr_res["primary_pathology"]
                elif cxr_pol == "positive" and cxr_top_prob >= 0.56:
                    # Aligned with verifier escalation threshold (0.56) on frontal PA views
                    polarity = "positive"
                    key_path = cxr_res["primary_pathology"]
                elif vlm_pol != "indeterminate":
                    polarity = vlm_pol
                    key_path = vlm_res["key_pathology"] or cxr_res["primary_pathology"]
                else:
                    polarity = cxr_pol
                    key_path = cxr_res["primary_pathology"]
                ev_conf = round(max(vlm_res["confidence"], cxr_res["confidence"]), 3)
            else:
                polarity = vlm_pol if vlm_pol != "indeterminate" else "negative"
                key_path = vlm_res["key_pathology"] or ("Normal" if polarity == "negative" else "Lateral thoracic finding")
                ev_conf = round(float(vlm_res["confidence"]), 3)

            if not primary_hypothesis and polarity == "positive":
                primary_hypothesis = key_path

            ev = EvidenceItem(
                evidence_id=ev_id,
                study_id=study_id,
                modality=modality,
                view=fetched["view"],
                asset_url=fetched["asset_url"],
                heatmap_url=cxr_res.get("heatmap_url") if cxr_res else None,
                finding_summary=vlm_res["finding_summary"],
                finding_polarity=polarity,
                key_pathology=key_path,
                confidence=ev_conf,
                roi=roi_obj,
                raw_metrics={
                    "cxr_probs": cxr_res["top_findings"] if cxr_res else {},
                    "vlm_backend": vlm_res.get("backend"),
                    "fallback_reason": vlm_res.get("fallback_reason"),
                    "cxr_backend": cxr_res.get("backend") if cxr_res else "skipped-lateral-ood",
                },
            )
            evidence.append(ev)
            evidence_paths[ev_id] = fetched["image_path"]
            _emit(state, AgentStepEvent(event_type="evidence", step=step, node="executor", message=f"Grounded {ev_id} ({ev.view})", payload=ev.model_dump()))

        elif modality == "CT":
            windows = action.get("windows") or ["lung"]
            primary_window = windows[0]
            t0 = time.perf_counter()
            ct_fetch = retrieval_server.fetch_ct_slice(case.case_id, study_id, window=primary_window)
            dt = (time.perf_counter() - t0) * 1000.0
            tc_ct = ToolCallRecord(
                step=step,
                server="retrieval",
                tool_name="fetch_ct_slice",
                arguments={"case_id": case.case_id, "study_id": study_id, "window": primary_window, "slice_index": ct_fetch["ct_meta"]["slice_index"]},
                summary=f"Extracted CT slice {ct_fetch['ct_meta']['slice_index'] + 1}/{ct_fetch['ct_meta']['num_slices']} in {primary_window} window.",
                latency_ms=round(dt, 1),
                estimated_tokens=360,
            )
            tool_calls.append(tc_ct)
            _emit(state, AgentStepEvent(event_type="tool_call", step=step, node="executor", message=tc_ct.summary, payload=tc_ct.model_dump()))

            # Optionally inspect mediastinal window as well for adenopathy/calcification
            extra_windows_note = ""
            if "mediastinal" in windows:
                t0 = time.perf_counter()
                med_fetch = retrieval_server.fetch_ct_slice(
                    case.case_id, study_id, slice_index=ct_fetch["ct_meta"]["slice_index"], window="mediastinal"
                )
                dt = (time.perf_counter() - t0) * 1000.0
                tc_med = ToolCallRecord(
                    step=step,
                    server="retrieval",
                    tool_name="fetch_ct_slice",
                    arguments={"case_id": case.case_id, "study_id": study_id, "window": "mediastinal", "slice_index": med_fetch["ct_meta"]["slice_index"]},
                    summary=f"Switched CT to Mediastinal Window (WL 40 / WW 400) for hilar/mediastinal assessment.",
                    latency_ms=round(dt, 1),
                    estimated_tokens=280,
                )
                tool_calls.append(tc_med)
                _emit(state, AgentStepEvent(event_type="tool_call", step=step, node="executor", message=tc_med.summary, payload=tc_med.model_dump()))
                extra_windows_note = " Reviewed across both Lung (WL -600/WW 1500) and Mediastinal (WL 40/WW 400) windows."

            t0 = time.perf_counter()
            vlm_res = vision_server.analyze_medical_image(
                case_id=case.case_id,
                study_id=study_id,
                modality="CT",
                clinical_question=(
                    f"Independently assess this windowed axial chest CT slice to confirm or rule out "
                    f"preliminary suspicion ({primary_hypothesis or case.patient.chief_complaint})."
                ),
                image_path=ct_fetch["image_path"],
            )
            dt = (time.perf_counter() - t0) * 1000.0
            tc_vlm = ToolCallRecord(
                step=step,
                server="vision",
                tool_name="analyze_medical_image",
                arguments={"case_id": case.case_id, "study_id": study_id, "modality": "CT"},
                summary=f"MedGemma (CT): {vlm_res['finding_summary'][:120]}",
                latency_ms=round(dt, 1),
                estimated_tokens=460,
            )
            tool_calls.append(tc_vlm)
            _emit(state, AgentStepEvent(event_type="tool_call", step=step, node="executor", message=tc_vlm.summary, payload=tc_vlm.model_dump()))

            roi_obj = None
            if vlm_res["finding_polarity"] == "positive":
                t0 = time.perf_counter()
                seg_res = vision_server.segment_lesion_roi(
                    case_id=case.case_id,
                    study_id=study_id,
                    modality="CT",
                    image_path=ct_fetch["image_path"],
                    seed_box=vlm_res.get("proposed_roi"),
                    label=vlm_res["key_pathology"],
                )
                dt = (time.perf_counter() - t0) * 1000.0
                if seg_res.get("roi"):
                    roi_obj = ROIBox(**seg_res["roi"])
                tc_seg = ToolCallRecord(
                    step=step,
                    server="vision",
                    tool_name="segment_lesion_roi",
                    arguments={"case_id": case.case_id, "study_id": study_id, "modality": "CT"},
                    summary=f"MedSAM CT segmentation ({seg_res['backend']}, area_ratio={seg_res['area_ratio']:.3f}).",
                    latency_ms=round(dt, 1),
                    estimated_tokens=110,
                )
                tool_calls.append(tc_seg)
                _emit(state, AgentStepEvent(event_type="tool_call", step=step, node="executor", message=tc_seg.summary, payload=tc_seg.model_dump()))

            ev = EvidenceItem(
                evidence_id=ev_id,
                study_id=study_id,
                modality="CT",
                view=ct_fetch["view"],
                asset_url=ct_fetch["asset_url"],
                slice_index=ct_fetch["ct_meta"]["slice_index"],
                ct_window=primary_window,
                finding_summary=vlm_res["finding_summary"] + extra_windows_note,
                finding_polarity=vlm_res["finding_polarity"],
                key_pathology=vlm_res["key_pathology"],
                confidence=vlm_res["confidence"],
                roi=roi_obj,
                raw_metrics={
                    "ct_meta": ct_fetch["ct_meta"],
                    "vlm_backend": vlm_res.get("backend"),
                    "fallback_reason": vlm_res.get("fallback_reason"),
                },
            )
            evidence.append(ev)
            evidence_paths[ev_id] = ct_fetch["image_path"]
            _emit(state, AgentStepEvent(event_type="evidence", step=step, node="executor", message=f"Grounded {ev_id} ({ev.view})", payload=ev.model_dump()))

        elif modality in {"PATHOLOGY", "LAB"}:
            t0 = time.perf_counter()
            pl_fetch = retrieval_server.fetch_pathology_or_lab(case.case_id, study_id)
            dt = (time.perf_counter() - t0) * 1000.0
            tc_pl = ToolCallRecord(
                step=step,
                server="retrieval",
                tool_name="fetch_pathology_or_lab",
                arguments={"case_id": case.case_id, "study_id": study_id},
                summary=f"Fetched {modality} record ({pl_fetch['view']}).",
                latency_ms=round(dt, 1),
                estimated_tokens=220,
            )
            tool_calls.append(tc_pl)
            _emit(state, AgentStepEvent(event_type="tool_call", step=step, node="executor", message=tc_pl.summary, payload=tc_pl.model_dump()))

            sdata = pl_fetch.get("structured_data", {})
            if modality == "PATHOLOGY" and pl_fetch.get("image_path"):
                t0 = time.perf_counter()
                vlm_res = vision_server.analyze_medical_image(
                    case_id=case.case_id,
                    study_id=study_id,
                    modality="PATHOLOGY",
                    clinical_question=f"Evaluate histopathology patch for {primary_hypothesis or 'pulmonary neoplasm'}",
                    image_path=pl_fetch["image_path"],
                )
                dt = (time.perf_counter() - t0) * 1000.0
                tc_vlm = ToolCallRecord(
                    step=step,
                    server="vision",
                    tool_name="analyze_medical_image",
                    arguments={"case_id": case.case_id, "study_id": study_id, "modality": "PATHOLOGY"},
                    summary=f"MedGemma (Pathology): {vlm_res['finding_summary'][:120]}",
                    latency_ms=round(dt, 1),
                    estimated_tokens=360,
                )
                tool_calls.append(tc_vlm)
                _emit(state, AgentStepEvent(event_type="tool_call", step=step, node="executor", message=tc_vlm.summary, payload=tc_vlm.model_dump()))
                summary = vlm_res["finding_summary"]
                polarity = vlm_res["finding_polarity"]
                key_path = vlm_res["key_pathology"]
                conf = vlm_res["confidence"]
            else:
                summary = sdata.get("summary", pl_fetch["description"])
                polarity = sdata.get("finding_polarity", "negative")
                key_path = sdata.get("key_pathology", "Normal inflammatory panel")
                conf = float(sdata.get("confidence", 0.94))

            ev = EvidenceItem(
                evidence_id=ev_id,
                study_id=study_id,
                modality=modality,
                view=pl_fetch["view"],
                asset_url=pl_fetch.get("asset_url"),
                finding_summary=summary,
                finding_polarity=polarity,
                key_pathology=key_path,
                confidence=conf,
                roi=None,
                raw_metrics={"values": sdata.get("values", {}), "vlm_backend": vlm_res.get("backend") if modality == "PATHOLOGY" and pl_fetch.get("image_path") else "structured-lab"},
            )
            evidence.append(ev)
            evidence_paths[ev_id] = pl_fetch.get("image_path")
            _emit(state, AgentStepEvent(event_type="evidence", step=step, node="executor", message=f"Grounded {ev_id} ({ev.view})", payload=ev.model_dump()))

    return {
        **state,
        "fetched_study_ids": fetched_ids,
        "evidence": evidence,
        "evidence_image_paths": evidence_paths,
        "tool_calls": tool_calls,
        "primary_hypothesis": primary_hypothesis,
    }


def verifier_node(state: CaseDiagnosisState) -> CaseDiagnosisState:
    step = state["step"]
    tool_calls = list(state.get("tool_calls", []))
    t0 = time.perf_counter()
    verification = verify_case_evidence(
        case=state["case"],
        evidence=state.get("evidence", []),
        evidence_image_paths=state.get("evidence_image_paths", {}),
        primary_hypothesis=state.get("primary_hypothesis", ""),
    )
    dt = (time.perf_counter() - t0) * 1000.0
    tc = ToolCallRecord(
        step=step,
        server="verification",
        tool_name="compute_cross_modal_score",
        arguments={"evidence_count": len(state.get("evidence", []))},
        summary=f"2-Tier Verifier verdict: {verification.status.value} (consistency={verification.consistency_score:.2f}).",
        latency_ms=round(dt, 1),
        estimated_tokens=190,
    )
    tool_calls.append(tc)
    _emit(
        state,
        AgentStepEvent(
            event_type="verification",
            step=step,
            node="verifier",
            message=verification.explanation,
            payload=verification.model_dump(),
        ),
    )
    return {**state, "verification": verification, "tool_calls": tool_calls}


def _route_after_verifier(state: CaseDiagnosisState) -> str:
    verification = state.get("verification")
    step = state.get("step", 0)
    max_steps = state.get("max_steps", get_settings().max_agent_steps)
    if (
        verification is not None
        and verification.status == VerificationStatus.INSUFFICIENT_EVIDENCE
        and step < max_steps
        and bool(verification.missing_modalities)
    ):
        return "planner"
    return "reporter"


def _synthesize_impression_from_evidence(
    evidence: list[EvidenceItem],
    verification: Any,
) -> tuple[str, list[str]]:
    """
    Synthesize primary diagnosis and differential diagnoses strictly from retrieved evidence
    ranked by clinical authority (PATHOLOGY > CT > CXR_LATERAL > LAB > CXR_PA).
    Never reads case.ground_truth to guarantee zero data leakage.
    """
    authority_rank = {"PATHOLOGY": 5, "CT": 4, "CXR_LATERAL": 3, "LAB": 2, "CXR_PA": 1}

    def _rank(ev: EvidenceItem) -> int:
        key = "CXR_LATERAL" if (ev.modality == "CXR" and "lateral" in ev.view.lower()) else ("CXR_PA" if ev.modality == "CXR" else ev.modality)
        return authority_rank.get(key, 0)

    concurrent = [e for e in evidence if e.modality != "PRIOR_CXR"]
    pos_concurrent = sorted(
        [e for e in concurrent if e.finding_polarity == "positive"],
        key=_rank,
        reverse=True,
    )
    has_normal_prior = any(e.modality == "PRIOR_CXR" and e.finding_polarity == "negative" for e in evidence)

    if not pos_concurrent:
        return (
            "No acute cardiopulmonary abnormality identified",
            [
                "No focal parenchymal consolidation or suspicious pulmonary nodule",
                "Correlate persistent clinical symptoms with non-pulmonary or airway etiologies",
            ],
        )

    lead = pos_concurrent[0]
    lead_label = (lead.key_pathology or verification.primary_hypothesis or "Thoracic abnormality").strip()
    supporting_mods = sorted({e.modality for e in pos_concurrent})

    if lead.modality == "PATHOLOGY":
        primary_dx = f"{lead_label} (imaging–pathology concordant)"
        diffs = [
            lead_label,
            "Metastatic pulmonary lesion (correlate with staging CT and immunohistochemistry)",
            "Granulomatous / organizing inflammatory mass",
        ]
    elif lead.modality == "CT":
        primary_dx = f"{lead_label} confirmed on multi-window chest CT"
        diffs = [
            lead_label,
            "Primary bronchogenic neoplasm — correlate with tissue biopsy",
            "Focal organizing pneumonia or infectious granuloma",
        ]
    else:
        interval_tag = " (acute interval onset vs. prior CXR)" if has_normal_prior else ""
        primary_dx = f"{lead_label}{interval_tag}"
        diffs = [
            lead_label,
            "Community-acquired pneumonia / focal airspace consolidation",
            "Focal atelectasis or post-infectious inflammatory opacity",
        ]

    # Add secondary distinct findings if multiple positive modalities contributed different terms
    for extra in pos_concurrent[1:]:
        lbl = (extra.key_pathology or "").strip()
        if lbl and lbl.lower() not in {d.lower() for d in diffs}:
            diffs.append(f"{lbl} ({extra.modality})")

    if len(supporting_mods) >= 2 and "concordant" not in primary_dx.lower() and "interval" not in primary_dx.lower():
        primary_dx = f"{primary_dx} (multi-source concordant)"

    return primary_dx, diffs[:4]


def reporter_node(state: CaseDiagnosisState) -> CaseDiagnosisState:
    settings = get_settings()
    case = state["case"]
    evidence = state.get("evidence", [])
    verification = state["verification"]
    guideline_hits = state.get("guideline_hits", [])

    cited_statements: list[ReportCitation] = []
    for ev in evidence:
        cited_statements.append(
            ReportCitation(
                sentence=f"[{ev.evidence_id}] {ev.modality} ({ev.view}): {ev.finding_summary}",
                evidence_ids=[ev.evidence_id],
                section="findings",
            )
        )

    if verification.has_conflict_alert:
        primary_dx = "Indeterminate — Cross-Modal Conflict Alert (Do Not Diagnose Pneumonia Without Physician Review)"
        diffs = [
            "Projectional / anatomical superimposition artifact on frontal radiograph",
            "Resolved or absent parenchymal airspace disease",
            "Re-evaluate clinical symptoms for non-pneumonic etiology",
        ]
        conflict_banner = (
            "CONFLICT ALERT: Preliminary frontal radiograph suspicion is contradicted by higher-authority "
            "concurrent studies ("
            + ", ".join(p.target_evidence_id for p in verification.conflict_pairs)
            + "). Physician review and mandatory resolution note are required prior to sign-off."
        )
        clinical_summary = (
            f"Multi-source cross-verification identified discordant findings for {case.patient.anonymized_id}. "
            f"{verification.explanation}"
        )
        cited_statements.append(
            ReportCitation(
                sentence=(
                    f"Cross-modal conflict detected: {verification.explanation} "
                    "Hold empirical pneumonia diagnosis pending radiologist adjudication."
                ),
                evidence_ids=[e.evidence_id for e in evidence],
                section="impression",
            )
        )
        cited_statements.append(
            ReportCitation(
                sentence="Action required: Physician must inspect conflicting views and document a conflict resolution note before unlocking patient summary export.",
                evidence_ids=[p.target_evidence_id for p in verification.conflict_pairs] or [e.evidence_id for e in evidence],
                section="recommendations",
            )
        )
    else:
        primary_dx, diffs = _synthesize_impression_from_evidence(evidence, verification)
        conflict_banner = None
        clinical_summary = (
            f"Case-level synthesis for {case.patient.anonymized_id} ({case.patient.age}{case.patient.sex}, "
            f"{case.patient.chief_complaint}): {primary_dx}. {verification.explanation}"
        )

        # Optional live LLM synthesis in non-mock modes (compact structured outputs from all 4 sub-models; zero ground_truth)
        if settings.use_remote_llm:
            llm_out = _call_orchestrator_llm(
                REPORTER_SYSTEM_PROMPT,
                json.dumps(
                    {
                        "patient": case.patient.model_dump(),
                        "verification_status": verification.status.value,
                        "consistency_score": verification.consistency_score,
                        "verification_explanation": verification.explanation,
                        "evidence": _compact_evidence_for_llm(evidence, verification),
                        "guidelines": [{"id": g["id"], "source": g["source"], "recommendation": g["recommendation"]} for g in guideline_hits],
                    }
                ),
            )
            if llm_out:
                if llm_out.get("primary_diagnosis"):
                    primary_dx = str(llm_out["primary_diagnosis"]).strip()
                if isinstance(llm_out.get("differential_diagnoses"), list) and llm_out["differential_diagnoses"]:
                    diffs = [str(x).strip() for x in llm_out["differential_diagnoses"] if str(x).strip()][:4]
                if llm_out.get("clinical_summary"):
                    clinical_summary = str(llm_out["clinical_summary"]).strip()

        cited_statements.append(
            ReportCitation(
                sentence=f"Case-level impression: {primary_dx}, supported by concordant multi-source evidence.",
                evidence_ids=[e.evidence_id for e in evidence],
                section="impression",
            )
        )
        rec_text = (
            guideline_hits[0]["recommendation"]
            if guideline_hits
            else "Correlate with clinical trajectory and obtain physician sign-off prior to patient discharge communication."
        )
        cited_statements.append(
            ReportCitation(
                sentence=f"Guideline-aligned recommendation: {rec_text}",
                evidence_ids=[e.evidence_id for e in evidence[-2:]],
                section="recommendations",
            )
        )

    # Filter out artifact/conflict-only guideline on concordant SUPPORTED cases so references stay clinically relevant
    relevant_guidelines = [
        g
        for g in guideline_hits
        if verification.has_conflict_alert or "CONFLICT" not in str(g.get("id", "")).upper()
    ] or guideline_hits[:1]

    report = DiagnosticReport(
        case_id=case.case_id,
        app_name=settings.app_name,
        primary_diagnosis=primary_dx,
        differential_diagnoses=diffs,
        verification_status=verification.status,
        has_conflict_alert=verification.has_conflict_alert,
        conflict_banner_message=conflict_banner,
        clinical_summary=clinical_summary,
        cited_statements=cited_statements,
        guideline_references=[f"{g['id']}: {g['source']}" for g in relevant_guidelines],
    )
    _emit(
        state,
        AgentStepEvent(
            event_type="report",
            step=state["step"],
            node="reporter",
            message=f"Generated evidence-grounded diagnostic report ({verification.status.value}).",
            payload=report.model_dump(),
        ),
    )
    return {**state, "report": report}


def build_agent_graph() -> Any:
    graph = StateGraph(CaseDiagnosisState)
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("verifier", verifier_node)
    graph.add_node("reporter", reporter_node)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "executor")
    graph.add_edge("executor", "verifier")
    graph.add_conditional_edges(
        "verifier",
        _route_after_verifier,
        {"planner": "planner", "reporter": "reporter"},
    )
    graph.add_edge("reporter", END)
    return graph.compile()


_COMPILED_GRAPH = build_agent_graph()


def run_case_agent(
    case_id: str,
    use_cache: bool = False,
    event_sink: Callable[[AgentStepEvent], None] | None = None,
) -> CaseRunResult:
    settings = get_settings()
    store = CaseStore()
    safety = SafetyManager()

    if use_cache and settings.enable_replay_cache:
        cached = store.load_replay_cache(case_id)
        if cached is not None:
            approval = safety.get_approval(case_id)
            if approval:
                cached.is_approved = True
                cached.approval_doctor = approval.doctor_name
                cached.approval_timestamp = approval.approved_at_utc
                cached.conflict_resolution_note = approval.conflict_resolution_note
            if event_sink:
                event_sink(
                    AgentStepEvent(
                        event_type="done",
                        step=cached.telemetry.agent_steps,
                        node="cache",
                        message="Loaded verified result from offline replay cache.",
                        payload=cached.model_dump(),
                    )
                )
            return cached

    case = store.get_case(case_id)
    phi_check = check_phi_deidentified(case)
    safety.record_audit(
        case_id=case_id,
        action="AGENT_RUN_STARTED",
        actor=f"{settings.app_name} ({settings.runtime_mode})",
        details={"phi_deidentified": phi_check.passed, "detected_phi": phi_check.detected_patterns},
    )

    get_vram_manager().reset_peak_stats()
    started = time.perf_counter()

    init_state: CaseDiagnosisState = {
        "case_id": case_id,
        "case": case,
        "study_index": [],
        "step": 0,
        "max_steps": settings.max_agent_steps,
        "planned_actions": [],
        "fetched_study_ids": [],
        "evidence": [],
        "evidence_image_paths": {},
        "guideline_hits": [],
        "tool_calls": [],
        "primary_hypothesis": "",
        "verification": None,
        "report": None,
        "started_at_perf": started,
        "event_sink": event_sink,
    }

    final_state = _COMPILED_GRAPH.invoke(init_state)
    total_ms = (time.perf_counter() - started) * 1000.0

    fetched_ids = final_state["fetched_study_ids"]
    skipped_ids = [s.study_id for s in case.studies if s.study_id not in fetched_ids]
    telemetry = compute_telemetry(
        case=case,
        fetched_study_ids=fetched_ids,
        tool_calls=final_state["tool_calls"],
        agent_steps=final_state["step"],
        total_latency_ms=total_ms,
        from_replay_cache=False,
    )

    approval = safety.get_approval(case_id)
    result = CaseRunResult(
        case_id=case.case_id,
        provenance_disclosure=case.provenance_disclosure,
        evidence=final_state["evidence"],
        fetched_study_ids=fetched_ids,
        skipped_study_ids=skipped_ids,
        tool_calls=final_state["tool_calls"],
        verification=final_state["verification"],
        report=final_state["report"],
        telemetry=telemetry,
        is_approved=bool(approval and approval.approved),
        approval_doctor=approval.doctor_name if approval else None,
        approval_timestamp=approval.approved_at_utc if approval else None,
        conflict_resolution_note=approval.conflict_resolution_note if approval else None,
    )

    if settings.enable_replay_cache:
        store.save_replay_cache(result)

    # Persist full structured execution trace to disk (keeps clinical UI uncluttered)
    trace_path = safety.audit_dir / f"{case_id}_trace.json"
    trace_path.write_text(
        json.dumps(
            {
                "case_id": case_id,
                "runtime_mode": telemetry.runtime_mode,
                "telemetry": telemetry.model_dump(),
                "evidence_backends": [
                    {
                        "evidence_id": e.evidence_id,
                        "modality": e.modality,
                        "vlm_backend": e.raw_metrics.get("vlm_backend"),
                        "fallback_reason": e.raw_metrics.get("fallback_reason"),
                    }
                    for e in result.evidence
                ],
                "tool_calls": [tc.model_dump() for tc in result.tool_calls],
                "verification": result.verification.model_dump(),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    safety.record_audit(
        case_id=case_id,
        action="AGENT_RUN_COMPLETED",
        actor=settings.app_name,
        details={
            "status": result.verification.status.value,
            "has_conflict_alert": result.verification.has_conflict_alert,
            "studies_fetched": telemetry.studies_fetched,
            "studies_total": telemetry.studies_total,
            "token_savings_pct": telemetry.estimated_token_savings_pct,
            "peak_vram_mb": telemetry.peak_vram_mb,
        },
    )

    if settings.unload_after_run:
        get_vram_manager().unload_all(include_ollama=False)

    if event_sink:
        event_sink(
            AgentStepEvent(
                event_type="done",
                step=final_state["step"],
                node="done",
                message="Case analysis completed.",
                payload=result.model_dump(),
            )
        )
    return result
