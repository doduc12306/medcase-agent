from __future__ import annotations

from typing import Any, Callable, TypedDict

from backend.schemas.agent import (
    AgentStepEvent,
    DiagnosticReport,
    ToolCallRecord,
    VerificationResult,
)
from backend.schemas.case import CaseMetadata, EvidenceItem


class CaseDiagnosisState(TypedDict, total=False):
    case_id: str
    case: CaseMetadata
    study_index: list[dict[str, Any]]
    step: int
    max_steps: int
    planned_actions: list[dict[str, Any]]
    fetched_study_ids: list[str]
    evidence: list[EvidenceItem]
    evidence_image_paths: dict[str, str | None]
    guideline_hits: list[dict[str, Any]]
    tool_calls: list[ToolCallRecord]
    primary_hypothesis: str
    verification: VerificationResult | None
    report: DiagnosticReport | None
    started_at_perf: float
    event_sink: Callable[[AgentStepEvent], None] | None
