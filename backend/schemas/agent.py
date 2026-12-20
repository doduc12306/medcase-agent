from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.schemas.case import EvidenceItem


class VerificationStatus(str, Enum):
    SUPPORTED = "SUPPORTED"
    CONFLICTING = "CONFLICTING"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class ToolCallRecord(BaseModel):
    step: int
    server: Literal["retrieval", "vision", "verification"]
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    summary: str
    latency_ms: float = 0.0
    estimated_tokens: int = 0


class CrossModalScore(BaseModel):
    """Tier 1 quantitative BiomedCLIP relative margin per evidence image."""

    evidence_id: str
    study_id: str
    modality: str
    positive_prompt: str
    normal_prompt: str
    positive_similarity: float
    normal_similarity: float
    relative_margin: float = Field(..., description="positive_similarity - normal_similarity")
    supports_hypothesis: bool


class ConflictPair(BaseModel):
    source_evidence_id: str
    target_evidence_id: str
    reason: str


class VerificationResult(BaseModel):
    """Output of the 2-tier Cross-Modal Consistency Engine."""

    status: VerificationStatus
    primary_hypothesis: str
    consistency_score: float = Field(..., ge=0.0, le=1.0)
    has_conflict_alert: bool = False
    missing_modalities: list[str] = Field(default_factory=list)
    cross_modal_scores: list[CrossModalScore] = Field(default_factory=list)
    conflict_pairs: list[ConflictPair] = Field(default_factory=list)
    explanation: str


class ReportCitation(BaseModel):
    sentence: str
    evidence_ids: list[str] = Field(default_factory=list)
    section: Literal["findings", "impression", "recommendations"] = "findings"


class DiagnosticReport(BaseModel):
    case_id: str
    app_name: str
    primary_diagnosis: str
    differential_diagnoses: list[str] = Field(default_factory=list)
    verification_status: VerificationStatus
    has_conflict_alert: bool
    conflict_banner_message: str | None = None
    clinical_summary: str
    cited_statements: list[ReportCitation] = Field(default_factory=list)
    guideline_references: list[str] = Field(default_factory=list)
    disclaimer: str = (
        "Clinical Decision Support only. AI findings must be independently verified "
        "and signed off by a licensed physician before clinical action or patient communication."
    )


class TelemetryMetrics(BaseModel):
    studies_total: int
    studies_fetched: int
    studies_skipped: int
    tool_calls_count: int
    agent_steps: int
    total_latency_ms: float
    estimated_tokens_used: int
    estimated_tokens_all_at_once: int
    estimated_token_savings_pct: float
    peak_vram_mb: float = 0.0
    runtime_mode: str = "mock"
    from_replay_cache: bool = False


class AgentStepEvent(BaseModel):
    """Streaming SSE event payload for real-time UI updates."""

    event_type: Literal["step", "tool_call", "evidence", "verification", "report", "done", "error"]
    step: int
    node: str
    message: str
    payload: dict[str, Any] = Field(default_factory=dict)


class CaseRunResult(BaseModel):
    case_id: str
    provenance_disclosure: str
    evidence: list[EvidenceItem]
    fetched_study_ids: list[str]
    skipped_study_ids: list[str]
    tool_calls: list[ToolCallRecord]
    verification: VerificationResult
    report: DiagnosticReport
    telemetry: TelemetryMetrics
    is_approved: bool = False
    approval_doctor: str | None = None
    approval_timestamp: str | None = None
    conflict_resolution_note: str | None = None
