from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from backend.config import get_settings


class GuidelineRAG:
    """Lightweight CPU clinical guideline retriever (Fleischner / ACR / RSNA / PDPO)."""

    def __init__(self, guidelines_path: Path | None = None) -> None:
        self._path = guidelines_path or get_settings().guidelines_path
        self._records: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        if self._path.exists():
            self._records = json.loads(self._path.read_text(encoding="utf-8"))
        else:
            self._records = []

    def query(self, clinical_query: str, top_k: int = 2) -> list[dict[str, Any]]:
        tokens = set(re.findall(r"[a-z0-9]+", clinical_query.lower()))
        scored: list[tuple[float, dict[str, Any]]] = []

        for rec in self._records:
            kw_set = {k.lower() for k in rec.get("keywords", [])}
            text_tokens = set(
                re.findall(
                    r"[a-z0-9]+",
                    f"{rec.get('topic', '')} {rec.get('recommendation', '')}".lower(),
                )
            )
            kw_hits = sum(2.5 for kw in kw_set if kw in clinical_query.lower() or kw in tokens)
            overlap = len(tokens & text_tokens) * 0.4
            score = round(kw_hits + overlap, 3)
            if score > 0:
                scored.append((score, rec))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                "id": rec["id"],
                "source": rec["source"],
                "topic": rec["topic"],
                "recommendation": rec["recommendation"],
                "relevance_score": score,
            }
            for score, rec in scored[:top_k]
        ]
