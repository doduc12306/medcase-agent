from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from PIL import Image

from backend.config import get_settings
from backend.models.base import get_vram_manager
from backend.schemas.case import ROIBox

logger = logging.getLogger(__name__)


def _extract_json_block(text: str) -> dict[str, Any] | None:
    """Parse structured JSON returned by VLM, tolerating markdown code fences."""
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidate = fenced.group(1) if fenced else None
    if candidate is None:
        brace = re.search(r"\{.*\}", text, flags=re.DOTALL)
        candidate = brace.group(0) if brace else None
    if not candidate:
        return None
    try:
        return json.loads(candidate)
    except Exception:
        return None


def _extract_kv_fields(text: str) -> dict[str, Any]:
    """Parse KEY: VALUE lines emitted by MedGemma when it skips JSON braces."""
    out: dict[str, Any] = {}
    m_sum = re.search(r"(?im)^\s*finding_summary\s*:\s*(.+)$", text)
    if m_sum:
        out["finding_summary"] = m_sum.group(1).strip().strip('"')
    m_pat = re.search(r"(?im)^\s*key_pathology\s*:\s*(.+)$", text)
    if m_pat:
        out["key_pathology"] = m_pat.group(1).strip().strip('"')
    m_pol = re.search(r"(?im)^\s*finding_polarity\s*:\s*(positive|negative|indeterminate)\b", text)
    if m_pol:
        out["finding_polarity"] = m_pol.group(1).lower()
    m_conf = re.search(r"(?im)^\s*confidence\s*:\s*([0-9]*\.?[0-9]+)", text)
    if m_conf:
        out["confidence"] = float(m_conf.group(1))
    m_roi = re.search(
        r"(?im)^\s*roi_box\s*:\s*\[\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)\s*\]",
        text,
    )
    if m_roi:
        out["roi_box"] = [float(m_roi.group(i)) for i in range(1, 5)]
    return out


def _strip_thinking_tokens(text: str) -> str:
    """
    Strip Gemma-3 / MedGemma-1.5 internal thinking blocks (<unused94>thought ... <unused95>).
    If a final answer follows <unused95>, keep only the final answer; if truncated mid-thought,
    strip the raw tag and prompt meta-chatter so only clinical findings remain.
    """
    if "<unused95>" in text:
        after = text.split("<unused95>", 1)[1].strip()
        if after:
            return after
    cleaned = re.sub(r"<unused\d+>\s*(?:thought)?\s*", "", text, flags=re.IGNORECASE)
    cleaned = re.sub(r"<think>.*?</think>", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    # Remove prompt-echoing scratchpad sentences if generation truncated before </thought>
    cleaned = re.sub(
        r"(?is)^.*?(?:analyze the image\s*:|cardiac silhouette\s*:|findings\s*:)",
        lambda m: "" if "analyze the image" in m.group(0).lower() else m.group(0),
        cleaned,
        count=1,
    )
    cleaned = re.sub(r"(?i)\b(?:the user wants me to[^.:\n]*[.:]?|\d+\.\s*analyze the image\s*:?)", "", cleaned)
    return cleaned.strip()


def _clean_summary_text(text: str, max_len: int = 340) -> str:
    """Strip leaked thinking tokens, repeated FINDINGS loops, metadata lines, and mid-word cuts."""
    cleaned = _strip_thinking_tokens(text)
    # Keep only the first non-empty block if model looped `FINDINGS: ... FINDINGS: ...`
    parts = [p.strip() for p in re.split(r"(?i)\bfindings\s*:", cleaned) if p.strip()]
    if parts:
        cleaned = parts[0]
    # Remove any trailing KEY_VALUE metadata block if present
    cleaned = re.split(r"(?im)^\s*(?:finding_summary|key_pathology|finding_polarity|confidence|roi_box)\s*:", cleaned)[0]
    cleaned = re.sub(r"```(?:json)?|```", "", cleaned)
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"(?m)^\s*[\*\-]\s+", "", cleaned)
    cleaned = re.sub(r"(?i)^\s*(?:image\s+analysis|radiology\s+report|chest\s+x-?ray\s+analysis)\s*:\s*", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        cleaned = re.sub(r"\s+", " ", _strip_thinking_tokens(text)).strip()

    # Deduplicate repeated consecutive sentences
    sents = re.split(r"(?<=[.!?])\s+", cleaned)
    deduped: list[str] = []
    seen_low: set[str] = set()
    for s in sents:
        s_clean = s.strip()
        key = s_clean.lower()
        if s_clean and key not in seen_low:
            seen_low.add(key)
            deduped.append(s_clean)
    cleaned = " ".join(deduped).strip()

    if len(cleaned) > max_len:
        cut = cleaned[:max_len]
        last_dot = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
        cleaned = cut[: last_dot + 1].strip() if last_dot > 80 else (cut.rsplit(" ", 1)[0].rstrip(",;:") + ".")
    elif cleaned and cleaned[-1] not in ".!?)":
        last_dot = max(cleaned.rfind("."), cleaned.rfind("!"), cleaned.rfind("?"))
        if last_dot > 60:
            cleaned = cleaned[: last_dot + 1].strip()
    return cleaned


def _infer_polarity_from_prose(text: str) -> str:
    """
    Negation-aware polarity inference for radiology prose.
    Avoids false negatives caused by sentences like 'The heart size appears normal' inside a pneumonia report.
    """
    low = text.lower()
    # Strip negated clauses (e.g. 'no pleural effusion or pneumothorax', 'without focal consolidation')
    cleaned = re.sub(
        r"\b(?:no|without|absent|negative for|free of|rules? out|no evidence of|neither)\b[^.;\n]*",
        " ",
        low,
    )
    pos_terms = (
        "pneumonia",
        "consolidation",
        "opacity",
        "opacities",
        "infiltrate",
        "infiltration",
        "nodule",
        "mass",
        "lesion",
        "effusion",
        "cardiomegaly",
        "enlarged heart",
        "enlarged cardiac",
        "atelectasis",
        "pneumothorax",
        "edema",
        "adenocarcinoma",
        "carcinoma",
        "malignan",
        "tumor",
        "abnormal",
    )
    if any(t in cleaned for t in pos_terms):
        return "positive"
    if any(
        k in low
        for k in (
            "no acute",
            "lungs are clear",
            "clear lung",
            "clear bilateral",
            "normal chest",
            "unremarkable",
            "within normal limits",
            "no focal",
            "normal lung",
        )
    ):
        return "negative"
    return "indeterminate"


def _parse_medgemma_output(decoded: str) -> dict[str, Any]:
    """Unified parser for MedGemma responses (JSON, KEY: VALUE, or raw radiology prose)."""
    clean_raw = _strip_thinking_tokens(decoded)
    parsed = _extract_json_block(clean_raw) or _extract_kv_fields(clean_raw)
    raw_summary = str(parsed.get("finding_summary") or "").strip()
    summary = _clean_summary_text(raw_summary if raw_summary else clean_raw)

    polarity = str(parsed.get("finding_polarity", "indeterminate")).lower().strip()
    if polarity not in {"positive", "negative", "indeterminate"}:
        polarity = "indeterminate"
    if polarity == "indeterminate":
        polarity = _infer_polarity_from_prose(summary or decoded)

    pathology = str(parsed.get("key_pathology") or "").strip()
    if not pathology or pathology.lower() in {"unspecified", "none", "null"}:
        if polarity == "negative":
            pathology = "Normal"
        else:
            # Extract first matching pathology label from summary
            low = (summary + " " + decoded).lower()
            for lbl in (
                "Lung adenocarcinoma",
                "Pulmonary nodule",
                "Pneumonia",
                "Consolidation",
                "Pleural effusion",
                "Cardiomegaly",
                "Lung opacity",
                "Atelectasis",
                "Pneumothorax",
                "Pulmonary edema",
            ):
                if lbl.lower().split()[-1] in low:
                    pathology = lbl
                    break
            else:
                pathology = "Thoracic abnormality"

    try:
        confidence = float(parsed.get("confidence", 0.80))
    except Exception:
        confidence = 0.80
    roi = _validate_normalized_box(parsed.get("roi_box"), label=pathology, confidence=confidence)
    return {
        "finding_summary": summary,
        "key_pathology": pathology,
        "finding_polarity": polarity,
        "confidence": round(max(0.0, min(1.0, confidence)), 3),
        "proposed_roi": roi.model_dump() if roi else None,
    }


def _validate_normalized_box(box: Any, label: str, confidence: float) -> ROIBox | None:
    """Geometric sanity check on VLM-proposed normalized [ymin, xmin, ymax, xmax] box."""
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        ymin, xmin, ymax, xmax = [float(v) for v in box]
        # Convert 0..1000 Gemini/MedGemma coordinate convention if detected
        if max(ymin, xmin, ymax, xmax) > 1.0:
            ymin, xmin, ymax, xmax = ymin / 1000.0, xmin / 1000.0, ymax / 1000.0, xmax / 1000.0
        ymin, ymax = sorted((max(0.0, min(1.0, ymin)), max(0.0, min(1.0, ymax))))
        xmin, xmax = sorted((max(0.0, min(1.0, xmin)), max(0.0, min(1.0, xmax))))
        h, w = ymax - ymin, xmax - xmin
        # Reject degenerate or full-image junk boxes
        if h < 0.03 or w < 0.03 or (h * w) > 0.72:
            return None
        return ROIBox(
            ymin=round(ymin, 3),
            xmin=round(xmin, 3),
            ymax=round(ymax, 3),
            xmax=round(xmax, 3),
            label=label,
            confidence=round(max(0.0, min(1.0, confidence)), 3),
            source="vlm_medgemma",
        )
    except Exception:
        return None


class MedGemmaVLM:
    """
    Specialist medical VLM wrapper (default: google/medgemma-1.5-4b-it; also supports
    medgemma-4b-it and medgemma-2-* via MEDGEMMA_MODEL_ID).
    Supports:
      - CXR (PA / Lateral / Prior longitudinal) interpretation
      - CT windowed slice interpretation + normalized lesion ROI coordinates for MedSAM
      - Histopathology (H&E patch) interpretation
    """

    def _load_real_model(self, device: str) -> tuple[Any, Any]:
        import torch
        import transformers
        from transformers import AutoProcessor

        settings = get_settings()
        model_ref = settings.medgemma_model_id
        is_local_dir = Path(model_ref).is_dir()
        token = None if is_local_dir else (settings.hf_token or None)
        load_opts: dict[str, Any] = {"local_files_only": True} if is_local_dir else {"token": token}

        try:
            processor = AutoProcessor.from_pretrained(model_ref, **load_opts)
        except json.JSONDecodeError:
            if is_local_dir:
                raise RuntimeError(
                    f"Corrupt or empty tokenizer.json in local directory '{model_ref}'. "
                    "Re-run the model cache cell to repair the flat local snapshot."
                )
            logger.warning("Corrupt cached tokenizer JSON detected for %s; forcing clean re-download", model_ref)
            processor = AutoProcessor.from_pretrained(model_ref, token=token, force_download=True)

        # Pin explicitly to GPU 0 when on CUDA (prevents accelerate `device_map='auto'` silent CPU offload!)
        kwargs: dict[str, Any] = {**load_opts, "device_map": {"": 0} if device == "cuda" else None}

        if device == "cuda" and settings.low_vram_mode:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        elif device == "cuda":
            kwargs["torch_dtype"] = torch.bfloat16
        else:
            kwargs["torch_dtype"] = torch.float32

        # Supports MedGemma 1.0, MedGemma 1.5 (AutoModelForImageTextToText), and MedGemma 2 (AutoModelForMultimodalLM)
        model_cls = (
            getattr(transformers, "AutoModelForMultimodalLM", None)
            if "medgemma-2" in model_ref.lower()
            else None
        ) or transformers.AutoModelForImageTextToText

        if device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        model = model_cls.from_pretrained(model_ref, **kwargs)
        model.eval()
        return processor, model

    def analyze_image(
        self,
        image_path: Path,
        modality: str,
        clinical_question: str,
        study_hint: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        settings = get_settings()
        study_hint = study_hint or {}

        if settings.is_mock or not settings.use_gpu_vision:
            return self._analyze_mock(modality, clinical_question, study_hint)

        try:
            return self._analyze_real(image_path, modality, clinical_question)
        except Exception as exc:
            logger.exception("MedGemma inference failed (%s); falling back to mock analysis", exc)
            out = self._analyze_mock(modality, clinical_question, study_hint)
            out["fallback_reason"] = f"{type(exc).__name__}: {exc}"
            return out

    def _analyze_real(self, image_path: Path, modality: str, clinical_question: str) -> dict[str, Any]:
        import torch

        settings = get_settings()
        vram = get_vram_manager()
        processor, model = vram.get_or_load(settings.medgemma_model_id, self._load_real_model)

        box_instruction = (
            'Also provide "roi_box": [ymin, xmin, ymax, xmax] normalized in [0.0, 1.0] if a focal lesion is visible, else null.'
            if modality.upper() in {"CT", "CXR", "PRIOR_CXR"}
            else 'Set "roi_box": null for histopathology patches.'
        )
        cxr_checklist = (
            "Systematically inspect cardiac silhouette (cardiomegaly), lung fields (consolidation, pneumonia, opacity, "
            "nodule/mass, atelectasis, edema), and pleura (effusion, pneumothorax). Set finding_polarity to \"positive\" "
            "if ANY clinically relevant cardiopulmonary abnormality is present, and \"negative\" only if lungs and heart appear normal.\n"
            if modality.upper() in {"CXR", "PRIOR_CXR"}
            else (
                "Evaluate the lung parenchyma objectively without confirmation bias. Set finding_polarity to \"positive\" "
                "ONLY if a clear focal solid nodule, mass, consolidation, or effusion is visible; if lung parenchyma is clear "
                "and unremarkable, set finding_polarity to \"negative\" and roi_box to null.\n"
                if modality.upper() == "CT"
                else ""
            )
        )
        prompt = (
            f"You are a board-certified thoracic specialist analyzing a {modality} medical image.\n"
            f"Clinical context/question: {clinical_question}\n"
            f"{cxr_checklist}"
            "Output ONLY a single compact JSON object starting with { and ending with }. "
            "Do NOT write a FINDINGS header, bullet list, or text outside JSON.\n"
            'Required JSON keys: "finding_summary" (1-2 concise clinical sentences, max 35 words), '
            '"key_pathology" (short label or "Normal"), '
            '"finding_polarity" ("positive" | "negative" | "indeterminate"), '
            '"confidence" (float 0..1), and "roi_box". '
            f"{box_instruction}"
        )

        image = Image.open(image_path).convert("RGB")
        # Pre-resize oversized radiographs to MedGemma's native 896px vision resolution for faster preprocessing
        if max(image.size) > 896:
            image.thumbnail((896, 896), Image.Resampling.LANCZOS)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        try:
            inputs = processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                enable_thinking=False,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(model.device)
        except TypeError:
            inputs = processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(model.device)

        input_len = inputs["input_ids"].shape[-1]
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                max_new_tokens=140,
                do_sample=False,
                repetition_penalty=1.18,
                no_repeat_ngram_size=6,
            )
        decoded = processor.decode(out[0][input_len:], skip_special_tokens=True).strip()
        vram.record_vram_usage()

        res = _parse_medgemma_output(decoded)
        res["backend"] = settings.medgemma_model_id
        return res

    def _analyze_mock(
        self,
        modality: str,
        clinical_question: str,
        study_hint: dict[str, Any],
    ) -> dict[str, Any]:
        mock_vlm = study_hint.get("mock_vlm", {})
        roi_data = mock_vlm.get("proposed_roi")
        roi = ROIBox(**roi_data) if roi_data else None
        return {
            "finding_summary": mock_vlm.get(
                "finding_summary",
                f"[{modality}] No focal acute parenchymal abnormality identified for query: {clinical_question}.",
            ),
            "key_pathology": mock_vlm.get("key_pathology", "Normal"),
            "finding_polarity": mock_vlm.get("finding_polarity", "negative"),
            "confidence": float(mock_vlm.get("confidence", 0.87)),
            "proposed_roi": roi.model_dump() if roi else None,
            "backend": f"mock-{get_settings().medgemma_model_id}",
        }
