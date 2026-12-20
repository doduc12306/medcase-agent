from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

PatientReportLanguage = Literal["en", "yue-hk", "bilingual"]


class PHICheckResult(BaseModel):
    passed: bool
    detected_patterns: list[str] = Field(default_factory=list)
    compliance_standard: str = "Hong Kong PDPO (Cap. 486) — On-Premise De-identified Processing"


class ApprovalRequest(BaseModel):
    doctor_name: str = Field(..., min_length=2, max_length=120)
    doctor_license_id: str = Field(default="HKMC-DEMO-001", max_length=64)
    clinical_override_impression: str | None = Field(
        default=None,
        max_length=1200,
        description="Optional physician-edited final diagnosis/impression replacing AI draft in patient export",
    )
    patient_instructions_override: str | None = Field(
        default=None,
        max_length=1500,
        description="Optional physician-edited follow-up instructions for patient summary PDF",
    )
    conflict_resolution_note: str | None = Field(
        default=None,
        max_length=1500,
        description="MANDATORY when case verification has_conflict_alert=True",
    )


class ApprovalRecord(BaseModel):
    case_id: str
    approved: bool
    doctor_name: str
    doctor_license_id: str
    approved_at_utc: str
    had_conflict_alert: bool
    ai_draft_diagnosis: str | None = None
    conflict_resolution_note: str | None = None
    clinical_override_impression: str | None = None
    patient_instructions_override: str | None = None


class CaseChatRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=600)


class CaseChatResponse(BaseModel):
    case_id: str
    question: str
    answer: str
    cited_evidence_ids: list[str] = Field(default_factory=list)
    backend: str = "mock"


class AuditEvent(BaseModel):
    event_id: str
    timestamp_utc: str
    case_id: str
    action: str
    actor: str
    details: dict = Field(default_factory=dict)
