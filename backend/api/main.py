from __future__ import annotations

import asyncio
import json
import queue
import threading
from pathlib import Path
from typing import Any, AsyncGenerator

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse

from backend.agent.graph import run_case_agent
from backend.agent.safety import SafetyManager, check_phi_deidentified
from backend.config import get_settings
from backend.models.base import get_vram_manager
from backend.schemas.agent import AgentStepEvent, CaseRunResult
from backend.schemas.case import CTWindowPreset
from backend.schemas.safety import ApprovalRequest, PatientReportLanguage
from backend.services.case_store import CaseStore
from backend.services.pdf_exporter import generate_patient_summary_pdf

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

settings = get_settings()
app = FastAPI(title=settings.app_name, version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_store = CaseStore()
_safety = SafetyManager()
_last_runs: dict[str, CaseRunResult] = {}


def _get_latest_run(case_id: str) -> CaseRunResult | None:
    if case_id in _last_runs:
        return _last_runs[case_id]
    cached = _store.load_replay_cache(case_id)
    if cached is not None:
        _last_runs[case_id] = cached
    return cached


@app.get("/", response_class=HTMLResponse)
def serve_temporary_ui() -> HTMLResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>Temporary UI not found</h1>", status_code=404)
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict[str, Any]:
    s = get_settings()
    return {
        "status": "ok",
        "app_name": s.app_name,
        "runtime_mode": s.runtime_mode,
        "low_vram_mode": s.low_vram_mode,
        "vram": get_vram_manager().status(),
        "mcp_servers": ["retrieval_server", "vision_server", "verification_server"],
    }


@app.get("/api/cases")
def list_cases() -> dict[str, Any]:
    s = get_settings()
    return {
        "app_name": s.app_name,
        "runtime_mode": s.runtime_mode,
        "cases": [c.model_dump() for c in _store.list_cases()],
    }


@app.get("/api/cases/{case_id}")
def get_case_detail(case_id: str) -> dict[str, Any]:
    try:
        case = _store.get_case(case_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    phi = check_phi_deidentified(case)
    approval = _safety.get_approval(case_id)
    return {
        "case": case.model_dump(),
        "phi_check": phi.model_dump(),
        "approval": approval.model_dump() if approval else None,
    }


@app.post("/api/cases/{case_id}/run")
def run_case(case_id: str, use_cache: bool = Query(default=False)) -> dict[str, Any]:
    try:
        result = run_case_agent(case_id=case_id, use_cache=use_cache)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    _last_runs[case_id] = result
    return result.model_dump()


@app.get("/api/cases/{case_id}/run/stream")
async def stream_case_run(case_id: str, use_cache: bool = Query(default=False)) -> StreamingResponse:
    try:
        _store.get_case(case_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    ev_queue: queue.Queue[AgentStepEvent | None] = queue.Queue()

    def _worker() -> None:
        try:
            res = run_case_agent(
                case_id=case_id,
                use_cache=use_cache,
                event_sink=lambda ev: ev_queue.put(ev),
            )
            _last_runs[case_id] = res
        except Exception as exc:
            ev_queue.put(
                AgentStepEvent(
                    event_type="error",
                    step=0,
                    node="error",
                    message=str(exc),
                )
            )
        finally:
            ev_queue.put(None)

    threading.Thread(target=_worker, daemon=True).start()

    async def _event_generator() -> AsyncGenerator[str, None]:
        loop = asyncio.get_running_loop()
        while True:
            item = await loop.run_in_executor(None, ev_queue.get)
            if item is None:
                break
            data = json.dumps(item.model_dump(), ensure_ascii=False)
            yield f"event: {item.event_type}\ndata: {data}\n\n"

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/assets/{case_id}/{study_id}")
def get_study_asset(
    case_id: str,
    study_id: str,
    slice_index: int | None = Query(default=None),
    window: CTWindowPreset = Query(default="lung"),
) -> Response:
    try:
        study = _store.get_study(case_id, study_id)
        if study.modality == "CT":
            idx = study.default_slice if slice_index is None else slice_index
            out_path, _meta = _store.render_ct_slice_to_file(case_id, study_id, slice_index=idx, window=window)
            return FileResponse(out_path, media_type="image/png")
        img_path = _store.resolve_study_path(case_id, study_id)
        if img_path is None:
            raise HTTPException(status_code=404, detail="Study has no visual asset")
        return FileResponse(img_path, media_type="image/png")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/assets/{case_id}/{study_id}/heatmap")
def get_study_heatmap(case_id: str, study_id: str) -> Response:
    heatmap_path = _store.get_heatmap_path(case_id, study_id)
    if not heatmap_path.exists():
        raise HTTPException(status_code=404, detail="Heatmap not generated yet; run agent first.")
    return FileResponse(heatmap_path, media_type="image/png")


@app.post("/api/cases/{case_id}/approve")
def approve_case(case_id: str, payload: ApprovalRequest) -> dict[str, Any]:
    run_res = _get_latest_run(case_id)
    if run_res is None:
        raise HTTPException(status_code=400, detail="Run the diagnostic agent on this case before physician sign-off.")
    try:
        record = _safety.approve_case(
            case_id=case_id,
            request=payload,
            had_conflict_alert=run_res.verification.has_conflict_alert,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    run_res.is_approved = True
    run_res.approval_doctor = record.doctor_name
    run_res.approval_timestamp = record.approved_at_utc
    run_res.conflict_resolution_note = record.conflict_resolution_note
    _last_runs[case_id] = run_res
    return record.model_dump()


@app.get("/api/cases/{case_id}/patient-pdf")
def download_patient_pdf(
    case_id: str,
    lang: PatientReportLanguage = Query(default="bilingual", description="en | yue-hk | bilingual"),
) -> Response:
    try:
        approval = _safety.require_approved(case_id)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc))

    run_res = _get_latest_run(case_id)
    if run_res is None:
        raise HTTPException(status_code=404, detail="No diagnostic report found for this case.")

    case = _store.get_case(case_id)
    pdf_bytes = generate_patient_summary_pdf(
        case=case,
        run_result=run_res,
        approval=approval,
        language=lang,
    )
    _safety.record_audit(
        case_id=case_id,
        action="PATIENT_PDF_EXPORTED",
        actor=approval.doctor_name,
        details={"language": lang, "bytes": len(pdf_bytes)},
    )
    filename = f"{case_id}_patient_summary_{lang}.pdf"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/cases/{case_id}/audit")
def get_audit_trail(case_id: str) -> dict[str, Any]:
    approval = _safety.get_approval(case_id)
    events = _safety.get_audit_trail(case_id)
    return {
        "case_id": case_id,
        "approval": approval.model_dump() if approval else None,
        "events": [e.model_dump() for e in events],
    }
