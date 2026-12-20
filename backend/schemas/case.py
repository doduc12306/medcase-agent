from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

CTWindowPreset = Literal["lung", "mediastinal", "bone"]
ModalityType = Literal["CXR", "CT", "PATHOLOGY", "LAB", "PRIOR_CXR", "US", "ECG"]


class ROIBox(BaseModel):
    """Normalized [0..1] bounding box and optional polygon contour for lesion grounding."""

    ymin: float = Field(..., ge=0.0, le=1.0)
    xmin: float = Field(..., ge=0.0, le=1.0)
    ymax: float = Field(..., ge=0.0, le=1.0)
    xmax: float = Field(..., ge=0.0, le=1.0)
    label: str = Field(default="lesion")
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    source: str = Field(default="medsam", description="Origin of ROI: gradcam_medsam | vlm_medsam | blob_fallback | mock")
    contour: list[list[float]] = Field(
        default_factory=list,
        description="Optional normalized [[x, y], ...] lesion boundary contour",
    )


class StudyMetadata(BaseModel):
    """Lightweight metadata listed before opening any imaging pixels."""

    study_id: str
    modality: ModalityType
    view: str = Field(..., description="e.g., PA, Lateral, Prior PA (-6m), Axial CT, H&E 20x, CBC/CRP")
    date: str
    description: str
    file_path: str | None = Field(default=None, description="Relative path inside the case folder")
    num_slices: int | None = Field(default=None, description="For 3D CT volumes")
    default_slice: int | None = Field(default=None)
    default_window: CTWindowPreset | None = Field(default=None)
    clinical_priority: Literal["primary", "confirmatory", "auxiliary"] = Field(default="auxiliary")
    structured_data: dict[str, Any] = Field(default_factory=dict, description="For lab results or pathology text")


class PatientProfile(BaseModel):
    """Anonymized patient demographics & history (PDPO-compliant, zero direct identifiers)."""

    anonymized_id: str
    age: int = Field(..., ge=0, le=120)
    sex: Literal["M", "F", "Other"]
    chief_complaint: str
    history_of_present_illness: str
    risk_factors: list[str] = Field(default_factory=list)
    vitals: dict[str, str] = Field(default_factory=dict)


class CaseMetadata(BaseModel):
    case_id: str
    title: str
    scenario_tag: str = Field(description="e.g., Multi-view + Longitudinal | Multi-modal | Cross-modal Conflict")
    provenance_disclosure: str = Field(
        description="Transparent dataset origin label for clinical & competition disclosure"
    )
    patient: PatientProfile
    studies: list[StudyMetadata]
    ground_truth: dict[str, Any] = Field(default_factory=dict)


class CaseSummary(BaseModel):
    case_id: str
    title: str
    scenario_tag: str
    provenance_disclosure: str
    total_studies: int
    age: int
    sex: str
    chief_complaint: str


class EvidenceItem(BaseModel):
    """A single grounded piece of evidence retrieved and analyzed during agent execution."""

    evidence_id: str = Field(..., description="e.g., E1, E2, E3")
    study_id: str
    modality: ModalityType
    view: str
    asset_url: str | None = None
    heatmap_url: str | None = None
    slice_index: int | None = None
    ct_window: CTWindowPreset | None = None
    finding_summary: str
    finding_polarity: Literal["positive", "negative", "indeterminate"] = "indeterminate"
    key_pathology: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    roi: ROIBox | None = None
    raw_metrics: dict[str, Any] = Field(default_factory=dict)
