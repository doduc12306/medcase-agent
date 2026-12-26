from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from backend.config import get_settings
from backend.models.ct_windowing import render_ct_slice_png
from backend.schemas.agent import CaseRunResult
from backend.schemas.case import CTWindowPreset, CaseMetadata, CaseSummary, StudyMetadata


class CaseStore:
    """Manages medical cases on disk, rendered CT/heatmap assets, and offline replay cache."""

    def __init__(self, cases_dir: Path | None = None, replay_cache_dir: Path | None = None) -> None:
        settings = get_settings()
        self.cases_dir = cases_dir or settings.cases_dir
        self.replay_cache_dir = replay_cache_dir or settings.replay_cache_dir
        self.rendered_dir = self.replay_cache_dir / "rendered_assets"
        self.rendered_dir.mkdir(parents=True, exist_ok=True)

    def list_cases(self) -> list[CaseSummary]:
        if not self.cases_dir.exists():
            return []
        summaries: list[CaseSummary] = []
        for meta_file in sorted(self.cases_dir.glob("*/metadata.json")):
            case = self._load_metadata_file(meta_file)
            summaries.append(
                CaseSummary(
                    case_id=case.case_id,
                    title=case.title,
                    scenario_tag=case.scenario_tag,
                    provenance_disclosure=case.provenance_disclosure,
                    total_studies=len(case.studies),
                    age=case.patient.age,
                    sex=case.patient.sex,
                    chief_complaint=case.patient.chief_complaint,
                )
            )
        return summaries

    def get_case(self, case_id: str) -> CaseMetadata:
        case_dir = self._safe_case_dir(case_id)
        meta_file = case_dir / "metadata.json"
        if not meta_file.exists():
            raise FileNotFoundError(f"Case '{case_id}' not found at {meta_file}")
        return self._load_metadata_file(meta_file)

    def get_study(self, case_id: str, study_id: str) -> StudyMetadata:
        case = self.get_case(case_id)
        for s in case.studies:
            if s.study_id == study_id:
                return s
        raise FileNotFoundError(f"Study '{study_id}' not found in case '{case_id}'")

    def resolve_study_path(self, case_id: str, study_id: str) -> Path | None:
        study = self.get_study(case_id, study_id)
        if not study.file_path:
            return None
        case_dir = self._safe_case_dir(case_id)
        resolved = (case_dir / study.file_path).resolve()
        if not str(resolved).startswith(str(case_dir.resolve())):
            raise ValueError("Invalid study file path")
        if not resolved.exists():
            raise FileNotFoundError(f"Study file not found: {resolved}")
        return resolved

    def render_ct_slice_to_file(
        self,
        case_id: str,
        study_id: str,
        slice_index: int | None = None,
        window: CTWindowPreset = "lung",
    ) -> tuple[Path, dict[str, Any]]:
        vol_path = self.resolve_study_path(case_id, study_id)
        if vol_path is None:
            raise FileNotFoundError(f"CT study '{study_id}' has no file_path")
        png_bytes, meta = render_ct_slice_png(vol_path, slice_index=slice_index, window=window)
        out_path = self.rendered_dir / f"{case_id}_{study_id}_s{meta['slice_index']}_{window}.png"
        if (not out_path.exists()) or (out_path.stat().st_mtime_ns < vol_path.stat().st_mtime_ns):
            out_path.write_bytes(png_bytes)
        return out_path, meta

    def get_web_display_image(self, case_id: str, study_id: str, src_path: Path, max_dim: int = 1024) -> tuple[Path, str]:
        """
        Return a fast web-optimized JPEG (~80 KB vs ~1.6 MB raw Open-i PNG) for browser viewing
        while keeping the original lossless PNG untouched for GPU vision models.
        """
        if src_path.stat().st_size <= 250_000:
            return src_path, "image/png"
        cached_jpg = self.rendered_dir / f"{case_id}_{study_id}_web.jpg"
        if cached_jpg.exists() and cached_jpg.stat().st_mtime_ns >= src_path.stat().st_mtime_ns:
            return cached_jpg, "image/jpeg"
        from PIL import Image

        with Image.open(src_path) as im:
            im_rgb = im.convert("RGB")
            im_rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            cached_jpg.parent.mkdir(parents=True, exist_ok=True)
            im_rgb.save(cached_jpg, format="JPEG", quality=90, optimize=True)
        return cached_jpg, "image/jpeg"

    def get_heatmap_path(self, case_id: str, study_id: str) -> Path:
        return self.rendered_dir / f"{case_id}_{study_id}_heatmap.png"

    def save_replay_cache(self, result: CaseRunResult) -> Path:
        self.replay_cache_dir.mkdir(parents=True, exist_ok=True)
        path = self.replay_cache_dir / f"{result.case_id}.json"
        path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        return path

    def load_replay_cache(self, case_id: str) -> CaseRunResult | None:
        path = self.replay_cache_dir / f"{case_id}.json"
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        res = CaseRunResult(**data)
        res.telemetry.from_replay_cache = True
        return res

    def _safe_case_dir(self, case_id: str) -> Path:
        if "/" in case_id or "\\" in case_id or ".." in case_id:
            raise ValueError(f"Invalid case_id: {case_id}")
        return self.cases_dir / case_id

    @staticmethod
    def _load_metadata_file(path: Path) -> CaseMetadata:
        return CaseMetadata(**json.loads(path.read_text(encoding="utf-8")))
