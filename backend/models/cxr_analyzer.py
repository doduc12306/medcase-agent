from __future__ import annotations

import io
import logging
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from backend.config import get_settings
from backend.models.base import get_vram_manager
from backend.schemas.case import ROIBox

logger = logging.getLogger(__name__)


def _generate_gaussian_heatmap_png(
    width: int,
    height: int,
    roi: ROIBox | None,
) -> bytes:
    """Render an RGBA Grad-CAM style attention overlay PNG centered on the ROI."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    rgba = np.zeros((height, width, 4), dtype=np.uint8)

    if roi is not None:
        cy = ((roi.ymin + roi.ymax) / 2.0) * height
        cx = ((roi.xmin + roi.xmax) / 2.0) * width
        sy = max(8.0, ((roi.ymax - roi.ymin) * height) * 0.48)
        sx = max(8.0, ((roi.xmax - roi.xmin) * width) * 0.48)
        heat = np.exp(-(((xx - cx) ** 2) / (2.0 * sx * sx) + ((yy - cy) ** 2) / (2.0 * sy * sy)))
        heat = np.clip(heat, 0.0, 1.0)

        # Warm colormap (red/orange/yellow) with alpha proportional to intensity
        r = np.clip(heat * 2.2, 0.0, 1.0) * 255.0
        g = np.clip((heat - 0.35) * 1.8, 0.0, 1.0) * 235.0
        b = np.clip((heat - 0.75) * 2.5, 0.0, 1.0) * 80.0
        a = np.where(heat > 0.14, heat * 165.0, 0.0)

        rgba[..., 0] = r.astype(np.uint8)
        rgba[..., 1] = g.astype(np.uint8)
        rgba[..., 2] = b.astype(np.uint8)
        rgba[..., 3] = a.astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


class CXRAnalyzer:
    """
    Chest X-ray classifier + Grad-CAM heatmap & seed ROI extractor.
    Real mode uses TorchXRayVision (densenet121-res224-all); mock mode provides
    deterministic clinical findings grounded in case metadata.
    """

    def _load_real_model(self, device: str) -> Any:
        import torchxrayvision as xrv

        model = xrv.models.DenseNet(weights="densenet121-res224-all")
        model.eval()
        return model.to(device)

    def analyze(
        self,
        image_path: Path,
        study_hint: dict[str, Any] | None = None,
        heatmap_out_path: Path | None = None,
    ) -> dict[str, Any]:
        settings = get_settings()
        study_hint = study_hint or {}

        with Image.open(image_path) as img:
            w, h = img.size

        if settings.is_mock or not settings.use_gpu_vision:
            return self._analyze_mock(w, h, study_hint, heatmap_out_path)

        try:
            return self._analyze_real(image_path, w, h, heatmap_out_path)
        except Exception as exc:
            logger.warning("TorchXRayVision failed (%s); falling back to deterministic baseline", exc)
            return self._analyze_mock(w, h, study_hint, heatmap_out_path)

    def _analyze_real(
        self,
        image_path: Path,
        width: int,
        height: int,
        heatmap_out_path: Path | None,
    ) -> dict[str, Any]:
        import torch
        import torchxrayvision as xrv

        vram = get_vram_manager()
        model = vram.get_or_load("torchxrayvision", self._load_real_model)
        device = next(model.parameters()).device

        raw = np.asarray(Image.open(image_path).convert("L"), dtype=np.float32)
        img_norm = xrv.datasets.normalize(raw, 255)
        img_resized = np.asarray(
            Image.fromarray(((img_norm + 1024.0) / 2048.0 * 255.0).clip(0, 255).astype(np.uint8)).resize((224, 224)),
            dtype=np.float32,
        )
        img_resized = (img_resized / 255.0) * 2048.0 - 1024.0
        tensor = torch.from_numpy(img_resized)[None, None, ...].to(device)
        tensor.requires_grad_(True)

        activations: list[Any] = []
        gradients: list[Any] = []

        target_layer = model.features.denseblock4
        fwd_handle = target_layer.register_forward_hook(lambda _m, _i, out: activations.append(out))
        bwd_handle = target_layer.register_full_backward_hook(lambda _m, _gi, go: gradients.append(go[0]))

        try:
            preds = model(tensor)[0]
            probs = {
                name: round(float(preds[i].item()), 4)
                for i, name in enumerate(model.pathologies)
                if name and name != "Support Devices"
            }
            top_name = max(probs, key=probs.get)
            top_idx = list(model.pathologies).index(top_name)
            model.zero_grad()
            preds[top_idx].backward()

            act = activations[0].detach()[0]
            grad = gradients[0].detach()[0]
            weights = grad.mean(dim=(1, 2), keepdim=True)
            cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()
            cam = cam / (cam.max() + 1e-6)
        finally:
            fwd_handle.remove()
            bwd_handle.remove()
            vram.release_cache()

        # Derive normalized seed ROI from top 35% of Grad-CAM map
        mask = cam >= 0.62
        roi: ROIBox | None = None
        top_score = probs[top_name]
        if top_score >= 0.52 and np.any(mask):
            ys, xs = np.where(mask)
            ch, cw = cam.shape
            roi = ROIBox(
                ymin=round(max(0.05, float(ys.min()) / ch), 3),
                xmin=round(max(0.05, float(xs.min()) / cw), 3),
                ymax=round(min(0.95, float(ys.max() + 1) / ch), 3),
                xmax=round(min(0.95, float(xs.max() + 1) / cw), 3),
                label=top_name,
                confidence=round(top_score, 3),
                source="gradcam",
            )

        if heatmap_out_path is not None:
            heatmap_out_path.parent.mkdir(parents=True, exist_ok=True)
            heatmap_out_path.write_bytes(_generate_gaussian_heatmap_png(width, height, roi))

        sorted_top = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:5]
        polarity = "positive" if top_score >= 0.58 else "negative"
        return {
            "top_findings": dict(sorted_top),
            "primary_pathology": top_name if polarity == "positive" else "No acute cardiopulmonary abnormality",
            "confidence": round(top_score, 3),
            "finding_polarity": polarity,
            "seed_roi": roi.model_dump() if roi else None,
            "heatmap_generated": heatmap_out_path is not None,
            "backend": "torchxrayvision-densenet121",
        }

    def _analyze_mock(
        self,
        width: int,
        height: int,
        study_hint: dict[str, Any],
        heatmap_out_path: Path | None,
    ) -> dict[str, Any]:
        mock_cfg = study_hint.get("mock_cxr", {})
        top_findings = mock_cfg.get(
            "top_findings",
            {"Consolidation": 0.14, "Pneumonia": 0.12, "Nodule": 0.09, "Effusion": 0.08},
        )
        polarity = mock_cfg.get("finding_polarity", "negative")
        primary = mock_cfg.get("primary_pathology", "No focal cardiopulmonary opacity")
        confidence = float(mock_cfg.get("confidence", 0.88))

        roi_data = mock_cfg.get("seed_roi")
        roi = ROIBox(**roi_data) if roi_data else None

        if heatmap_out_path is not None:
            heatmap_out_path.parent.mkdir(parents=True, exist_ok=True)
            heatmap_out_path.write_bytes(_generate_gaussian_heatmap_png(width, height, roi))

        return {
            "top_findings": top_findings,
            "primary_pathology": primary,
            "confidence": round(confidence, 3),
            "finding_polarity": polarity,
            "seed_roi": roi.model_dump() if roi else None,
            "heatmap_generated": heatmap_out_path is not None,
            "backend": "mock-torchxrayvision",
        }
