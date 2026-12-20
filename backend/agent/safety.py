from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.config import get_settings
from backend.schemas.case import CaseMetadata
from backend.schemas.safety import ApprovalRecord, ApprovalRequest, AuditEvent, PHICheckResult

# Direct PHI regex patterns monitored under Hong Kong PDPO (Cap. 486)
_PHI_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("HKID", re.compile(r"\b[A-Z]{1,2}\d{6}\([0-9A]\)", re.IGNORECASE)),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("PHONE", re.compile(r"\b(?:\+852[-\s]?)?[2-9]\d{3}[-\s]?\d{4}\b")),
]


def check_phi_deidentified(case: CaseMetadata) -> PHICheckResult:
    """Verify anonymized patient text contains no direct HKID, email, or phone identifiers."""
    blob = " ".join(
        [
            case.patient.anonymized_id,
            case.patient.chief_complaint,
            case.patient.history_of_present_illness,
            " ".join(case.patient.risk_factors),
        ]
    )
    hits: list[str] = []
    for label, pattern in _PHI_PATTERNS:
        if pattern.search(blob):
            hits.append(label)
    return PHICheckResult(passed=(len(hits) == 0), detected_patterns=hits)


class SafetyManager:
    """Manages physician approval gate, mandatory conflict resolution notes, and PDPO audit logs."""

    def __init__(self, audit_dir: Path | None = None) -> None:
        self.audit_dir = audit_dir or get_settings().audit_log_dir
        self.audit_dir.mkdir(parents=True, exist_ok=True)

    def _approval_file(self, case_id: str) -> Path:
        return self.audit_dir / f"{case_id}_approval.json"

    def _audit_file(self, case_id: str) -> Path:
        return self.audit_dir / f"{case_id}_audit.jsonl"

    def record_audit(self, case_id: str, action: str, actor: str, details: dict[str, Any] | None = None) -> AuditEvent:
        event = AuditEvent(
            event_id=str(uuid.uuid4())[:8],
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            case_id=case_id,
            action=action,
            actor=actor,
            details=details or {},
        )
        with self._audit_file(case_id).open("a", encoding="utf-8") as fh:
            fh.write(event.model_dump_json() + "\n")
        return event

    def get_audit_trail(self, case_id: str) -> list[AuditEvent]:
        path = self._audit_file(case_id)
        if not path.exists():
            return []
        events: list[AuditEvent] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                events.append(AuditEvent(**json.loads(line)))
        return events

    def get_approval(self, case_id: str) -> ApprovalRecord | None:
        path = self._approval_file(case_id)
        if not path.exists():
            return None
        return ApprovalRecord(**json.loads(path.read_text(encoding="utf-8")))

    def clear_approval(self, case_id: str) -> None:
        path = self._approval_file(case_id)
        if path.exists():
            path.unlink()

    def approve_case(
        self,
        case_id: str,
        request: ApprovalRequest,
        had_conflict_alert: bool,
        ai_draft_diagnosis: str | None = None,
    ) -> ApprovalRecord:
        note = (request.conflict_resolution_note or "").strip()
        if had_conflict_alert and not note:
            raise ValueError(
                "Conflict alert is active on this case: a non-empty conflict_resolution_note "
                "from the reviewing physician is mandatory before sign-off."
            )

        override_imp = (request.clinical_override_impression or "").strip() or None
        override_inst = (request.patient_instructions_override or "").strip() or None

        record = ApprovalRecord(
            case_id=case_id,
            approved=True,
            doctor_name=request.doctor_name.strip(),
            doctor_license_id=request.doctor_license_id.strip(),
            approved_at_utc=datetime.now(timezone.utc).isoformat(),
            had_conflict_alert=had_conflict_alert,
            ai_draft_diagnosis=ai_draft_diagnosis,
            conflict_resolution_note=note or None,
            clinical_override_impression=override_imp,
            patient_instructions_override=override_inst,
        )
        self._approval_file(case_id).write_text(record.model_dump_json(indent=2), encoding="utf-8")
        self.record_audit(
            case_id=case_id,
            action="PHYSICIAN_APPROVAL_SIGNED",
            actor=f"{record.doctor_name} ({record.doctor_license_id})",
            details={
                "had_conflict_alert": had_conflict_alert,
                "ai_draft_diagnosis": ai_draft_diagnosis,
                "physician_edited_draft": bool(override_imp or override_inst),
                "conflict_resolution_note": record.conflict_resolution_note,
                "clinical_override_impression": record.clinical_override_impression,
                "patient_instructions_override": record.patient_instructions_override,
            },
        )
        return record

    def require_approved(self, case_id: str) -> ApprovalRecord:
        rec = self.get_approval(case_id)
        if rec is None or not rec.approved:
            raise PermissionError(
                f"Patient report for '{case_id}' is locked until a licensed physician completes approval."
            )
        return rec
