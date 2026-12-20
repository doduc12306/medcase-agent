from __future__ import annotations

from backend.config import get_settings
from backend.models.base import get_vram_manager
from backend.schemas.agent import TelemetryMetrics, ToolCallRecord
from backend.schemas.case import CaseMetadata

# Conservative token equivalents per study modality when dumped all-at-once into a VLM
MODALITY_IMAGE_TOKENS: dict[str, int] = {
    "CXR": 1024,
    "PRIOR_CXR": 1024,
    "CT": 3600,  # Multi-slice CT stack all-at-once
    "PATHOLOGY": 1536,
    "LAB": 320,
    "US": 1024,
    "ECG": 768,
}


def compute_telemetry(
    case: CaseMetadata,
    fetched_study_ids: list[str],
    tool_calls: list[ToolCallRecord],
    agent_steps: int,
    total_latency_ms: float,
    from_replay_cache: bool = False,
) -> TelemetryMetrics:
    settings = get_settings()
    studies_total = len(case.studies)
    unique_fetched = list(dict.fromkeys(fetched_study_ids))
    studies_fetched = len(unique_fetched)
    studies_skipped = max(0, studies_total - studies_fetched)

    # All-at-once baseline: loading every study + all CT slices + prompt overhead
    all_at_once_tokens = 450 + sum(MODALITY_IMAGE_TOKENS.get(s.modality, 1024) for s in case.studies)

    # Actual on-demand token estimate (selective slices + compact JSON tool calls)
    used_tokens = 280 + sum(max(80, tc.estimated_tokens) for tc in tool_calls)
    used_tokens = min(used_tokens, all_at_once_tokens)

    savings_pct = round(max(0.0, (1.0 - used_tokens / max(all_at_once_tokens, 1)) * 100.0), 1)
    peak_vram = get_vram_manager().record_vram_usage()

    return TelemetryMetrics(
        studies_total=studies_total,
        studies_fetched=studies_fetched,
        studies_skipped=studies_skipped,
        tool_calls_count=len(tool_calls),
        agent_steps=agent_steps,
        total_latency_ms=round(total_latency_ms, 1),
        estimated_tokens_used=used_tokens,
        estimated_tokens_all_at_once=all_at_once_tokens,
        estimated_token_savings_pct=savings_pct,
        peak_vram_mb=peak_vram,
        runtime_mode=settings.runtime_mode,
        from_replay_cache=from_replay_cache,
    )
