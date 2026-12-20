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
    clinical_override_impression: str | None = Field(default=None, max_length=1000)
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
    conflict_resolution_note: str | None = None
    clinical_override_impression: str | None = None


class AuditEvent(BaseModel):
    event_id: str
    timestamp_utc: str
    case_id: str
    action: str
    actor: str
    details: dict = Field(default_factory=dict)
