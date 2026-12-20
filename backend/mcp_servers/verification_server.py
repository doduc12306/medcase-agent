from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.mcp_servers.factory import create_fastmcp
from backend.models.biomedclip_scorer import BiomedCLIPScorer
from backend.models.guideline_rag import GuidelineRAG

mcp = create_fastmcp("medcase-verification-server")
_scorer = BiomedCLIPScorer()
_rag = GuidelineRAG()


@mcp.tool()
def compute_cross_modal_score(
    image_path: str | None,
    positive_prompt: str,
    normal_prompt: str,
    finding_polarity: str = "indeterminate",
    modality: str = "CXR",
) -> dict[str, Any]:
    """Compute Tier-1 BiomedCLIP relative margin (sim_positive - sim_normal) on CPU in LOW_VRAM_MODE."""
    resolved = Path(image_path) if image_path else None
    return _scorer.score_relative_margin(
        image_path=resolved,
        positive_prompt=positive_prompt,
        normal_prompt=normal_prompt,
        finding_polarity=finding_polarity,
        modality=modality,
    )


@mcp.tool()
def query_clinical_guideline(clinical_query: str, top_k: int = 2) -> dict[str, Any]:
    """Retrieve matching clinical recommendations from thoracic guideline knowledge base."""
    hits = _rag.query(clinical_query, top_k=top_k)
    return {"query": clinical_query, "count": len(hits), "guidelines": hits}


if __name__ == "__main__":
    mcp.run()
