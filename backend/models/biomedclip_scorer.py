from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from PIL import Image

from backend.config import get_settings
from backend.models.base import get_vram_manager

logger = logging.getLogger(__name__)


def _wrap_hf_tokenizer(tokenizer_source: str) -> Any:
    """Wrap transformers AutoTokenizer directly so BiomedCLIP works cleanly across transformers 4.x & 5.x."""
    from transformers import AutoTokenizer

    hf_tok = AutoTokenizer.from_pretrained(tokenizer_source)

    def _tokenize(texts: list[str], context_length: int = 256) -> Any:
        enc = hf_tok(
            texts,
            padding="max_length",
            truncation=True,
            max_length=context_length,
            return_tensors="pt",
        )
        return enc["input_ids"]

    return _tokenize


class BiomedCLIPScorer:
    """
    Tier 1 Cross-Modal Scorer computing BiomedCLIP Relative Margin:
        margin = sim(image, positive_prompt) - sim(image, normal_prompt)

    Supports both flat local Drive directories (zero symlinks / zero re-download)
    and Hugging Face `hf-hub:` IDs, with safe handling for modern `transformers` versions.
    Automatically placed on CPU in LOW_VRAM_MODE (0 GB VRAM).
    """

    def _load_real_model(self, device: str) -> tuple[Any, Any, Any]:
        import torch
        import open_clip

        settings = get_settings()
        model_ref = settings.biomedclip_model_id.strip()
        raw_local = model_ref[len("local-dir:") :] if model_ref.startswith("local-dir:") else model_ref
        local_dir = Path(raw_local)

        if local_dir.is_dir() and (local_dir / "open_clip_config.json").exists():
            # Load cleanly from flat local snapshot (no Drive FUSE symlinks, no network)
            cfg = json.loads((local_dir / "open_clip_config.json").read_text(encoding="utf-8"))
            model_cfg = cfg["model_cfg"]
            preprocess_cfg = cfg.get("preprocess_cfg", {})

            bert_dir = local_dir.parent / "biomedbert"
            if bert_dir.is_dir() and (bert_dir / "config.json").exists():
                model_cfg["text_cfg"]["hf_model_name"] = str(bert_dir)
                model_cfg["text_cfg"]["hf_tokenizer_name"] = str(bert_dir)

            try:
                model, _, preprocess = open_clip.create_model_and_transforms(f"local-dir:{local_dir}")
            except Exception:
                # Direct CustomTextCLIP construction immune to open_clip/transformers factory incompatibilities
                from open_clip.model import CustomTextCLIP
                from open_clip.transform import PreprocessCfg, image_transform_v2

                model = CustomTextCLIP(**model_cfg)
                weights_file = local_dir / "open_clip_pytorch_model.bin"
                state = torch.load(weights_file, map_location="cpu", weights_only=False)
                if isinstance(state, dict) and "state_dict" in state:
                    state = state["state_dict"]
                # Strip legacy BERT buffer removed in modern transformers
                state.pop("text.transformer.embeddings.position_ids", None)
                model.load_state_dict(state, strict=False)
                preprocess = image_transform_v2(PreprocessCfg(**preprocess_cfg), is_train=False)

            model.eval()
            tok_src = str(local_dir) if (local_dir / "tokenizer.json").exists() or (local_dir / "vocab.txt").exists() else model_cfg["text_cfg"]["hf_tokenizer_name"]
            tokenizer = _wrap_hf_tokenizer(tok_src)
            return model.to(device), preprocess, tokenizer

        # Fallback: standard hf-hub identifier
        model, preprocess = open_clip.create_model_from_pretrained(model_ref)
        try:
            tokenizer = open_clip.get_tokenizer(model_ref)
        except Exception:
            hf_id = model_ref.replace("hf-hub:", "")
            tokenizer = _wrap_hf_tokenizer(hf_id)
        model.eval()
        return model.to(device), preprocess, tokenizer

    def score_relative_margin(
        self,
        image_path: Path | None,
        positive_prompt: str,
        normal_prompt: str,
        finding_polarity: str = "indeterminate",
        modality: str = "CXR",
    ) -> dict[str, Any]:
        settings = get_settings()
        if settings.is_mock or not settings.use_gpu_vision or image_path is None or not image_path.exists():
            return self._score_mock(positive_prompt, normal_prompt, finding_polarity, modality)

        try:
            return self._score_real(image_path, positive_prompt, normal_prompt)
        except Exception as exc:
            logger.exception("BiomedCLIP scoring failed (%s); using calibrated fallback", exc)
            return self._score_mock(positive_prompt, normal_prompt, finding_polarity, modality)

    def _score_real(self, image_path: Path, positive_prompt: str, normal_prompt: str) -> dict[str, Any]:
        import torch

        vram = get_vram_manager()
        model, preprocess, tokenizer = vram.get_or_load(
            "biomedclip",
            self._load_real_model,
            prefer_cpu_in_low_vram=True,
        )
        device = next(model.parameters()).device

        image = preprocess(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)
        texts = tokenizer([positive_prompt, normal_prompt], context_length=256).to(device)

        with torch.inference_mode():
            img_feat = model.encode_image(image)
            txt_feat = model.encode_text(texts)
            img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
            txt_feat = txt_feat / txt_feat.norm(dim=-1, keepdim=True)
            sims = (img_feat @ txt_feat.T)[0].cpu().tolist()

        pos_sim = round(float(sims[0]), 4)
        norm_sim = round(float(sims[1]), 4)
        margin = round(pos_sim - norm_sim, 4)
        return {
            "positive_similarity": pos_sim,
            "normal_similarity": norm_sim,
            "relative_margin": margin,
            "supports_hypothesis": margin > 0.015,
            "backend": f"biomedclip-{device}",
        }

    def _score_mock(
        self,
        positive_prompt: str,
        normal_prompt: str,
        finding_polarity: str,
        modality: str,
    ) -> dict[str, Any]:
        if finding_polarity == "positive":
            pos_sim = 0.392 if modality.upper() in {"CT", "PATHOLOGY"} else 0.371
            norm_sim = 0.289
        elif finding_polarity == "negative":
            pos_sim = 0.281
            norm_sim = 0.386 if modality.upper() in {"CT", "CXR", "PRIOR_CXR"} else 0.365
        else:
            pos_sim = 0.324
            norm_sim = 0.320

        margin = round(pos_sim - norm_sim, 4)
        return {
            "positive_similarity": pos_sim,
            "normal_similarity": norm_sim,
            "relative_margin": margin,
            "supports_hypothesis": margin > 0.015,
            "backend": "mock-biomedclip",
        }
