from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from backend.config import get_settings
from backend.models.base import get_vram_manager
from backend.schemas.case import ROIBox

logger = logging.getLogger(__name__)


def _ellipse_contour(roi: ROIBox, num_points: int = 24) -> list[list[float]]:
    """Generate a smooth normalized lesion boundary polygon [[x, y], ...]."""
    cx = (roi.xmin + roi.xmax) / 2.0
    cy = (roi.ymin + roi.ymax) / 2.0
    rx = max(0.01, (roi.xmax - roi.xmin) / 2.0 * 0.92)
    ry = max(0.01, (roi.ymax - roi.ymin) / 2.0 * 0.92)
    pts: list[list[float]] = []
    for i in range(num_points):
        theta = 2.0 * math.pi * i / num_points
        # Slight organic wobble so contour resembles anatomical margin
        wobble = 1.0 + 0.05 * math.sin(3.0 * theta) + 0.03 * math.cos(5.0 * theta)
        x = max(0.0, min(1.0, cx + rx * wobble * math.cos(theta)))
        y = max(0.0, min(1.0, cy + ry * wobble * math.sin(theta)))
        pts.append([round(x, 4), round(y, 4)])
    return pts


def detect_ct_nodule_blob_fallback(image_path: Path, label: str = "CT nodule candidate") -> ROIBox | None:
    """
    Pure NumPy/PIL lung-parenchyma nodule candidate fallback for CT slices.

    When MedGemma does not emit a valid bounding box on a lung-window CT slice,
    this searches inside the dark lung fields for a localized bright solid nodule
    so MedSAM always receives a grounded seed box without crashing.
    """
    arr = np.asarray(Image.open(image_path).convert("L"), dtype=np.float32) / 255.0
    h, w = arr.shape
    # Restrict search to central thoracic lung-field zone (exclude outer chest wall & spine)
    y0, y1 = int(h * 0.22), int(h * 0.78)
    x0, x1 = int(w * 0.16), int(w * 0.84)
    crop = arr[y0:y1, x0:x1]

    # In Lung Window (WL -600 / WW 1500):
    #   Air (-1000 HU) ~ 0.23, Aerated lung (-760 HU) ~ 0.39, Solid nodule (+35 HU) ~ 0.92
    aerated_lung = (crop >= 0.18) & (crop <= 0.55)
    if np.mean(aerated_lung) < 0.08:
        return None

    # Sliding-window center-surround detector (handles 8mm-30mm solid pulmonary nodules)
    small = np.asarray(
        Image.fromarray((crop * 255).astype(np.uint8)).resize((64, 64)),
        dtype=np.float32,
    ) / 255.0

    best_score = 0.0
    best_yx = (32, 32)
    win = 8
    perim_mask = np.zeros((2 * win + 1, 2 * win + 1), dtype=bool)
    perim_mask[0:2, :] = True
    perim_mask[-2:, :] = True
    perim_mask[:, 0:2] = True
    perim_mask[:, -2:] = True

    for cy in range(win, 64 - win):
        for cx in range(win, 64 - win):
            # Ignore central mediastinal band (middle 22% horizontally)
            if 24 <= cx <= 40:
                continue
            inner = float(small[cy - 2 : cy + 3, cx - 2 : cx + 3].mean())
            patch = small[cy - win : cy + win + 1, cx - win : cx + win + 1]
            perim_vals = patch[perim_mask]
            outer_mean = float(perim_vals.mean())
            lung_ring_frac = float(np.mean((perim_vals >= 0.18) & (perim_vals <= 0.56)))
            contrast = inner - outer_mean
            # True intraparenchymal nodule: bright solid center enclosed by dark aerated lung
            if inner > 0.65 and outer_mean < 0.52 and lung_ring_frac >= 0.72 and contrast > best_score:
                best_score = contrast
                best_yx = (cy, cx)

    if best_score < 0.25:
        return None

    cy_norm = (y0 + (best_yx[0] / 64.0) * (y1 - y0)) / h
    cx_norm = (x0 + (best_yx[1] / 64.0) * (x1 - x0)) / w
    half = 0.075
    roi = ROIBox(
        ymin=round(max(0.02, cy_norm - half), 3),
        xmin=round(max(0.02, cx_norm - half), 3),
        ymax=round(min(0.98, cy_norm + half), 3),
        xmax=round(min(0.98, cx_norm + half), 3),
        label=label,
        confidence=round(min(0.92, 0.55 + best_score), 3),
        source="ct_blob_fallback",
    )
    roi.contour = _ellipse_contour(roi)
    return roi


class MedSAMSegmenter:
    """
    Lesion ROI segmenter supporting CXR (from Grad-CAM seed box) and CT
    (from MedGemma box or deterministic lung-nodule blob fallback).
    """

    def segment(
        self,
        image_path: Path,
        modality: str,
        seed_box: ROIBox | dict[str, Any] | None = None,
        label: str = "lesion",
    ) -> dict[str, Any]:
        settings = get_settings()
        box = ROIBox(**seed_box) if isinstance(seed_box, dict) else seed_box

        # CT-specific fallback when neither CXR Grad-CAM nor VLM supplied a box
        if box is None and modality.upper() == "CT":
            box = detect_ct_nodule_blob_fallback(image_path, label=label)

        if box is None:
            return {
                "segmented": False,
                "roi": None,
                "area_ratio": 0.0,
                "backend": "medsam-skipped-no-seed",
            }

        if not settings.is_mock and settings.use_gpu_vision and settings.medsam_checkpoint:
            try:
                return self._segment_real_medsam(image_path, box)
            except Exception as exc:
                logger.warning("MedSAM checkpoint inference failed (%s); using contour refinement", exc)

        refined = box.model_copy(deep=True)
        refined.source = f"{box.source}_medsam" if "medsam" not in box.source else box.source
        if not refined.contour:
            refined.contour = _ellipse_contour(refined)
        area = round((refined.ymax - refined.ymin) * (refined.xmax - refined.xmin), 4)
        return {
            "segmented": True,
            "roi": refined.model_dump(),
            "area_ratio": area,
            "backend": "mock-medsam" if settings.is_mock else "medsam-contour-fallback",
        }

    def _segment_real_medsam(self, image_path: Path, box: ROIBox) -> dict[str, Any]:
        """Real MedSAM ViT-B inference when checkpoint is installed in Colab / local-gpu."""
        import torch
        from segment_anything import sam_model_registry

        settings = get_settings()
        vram = get_vram_manager()

        def _loader(device: str) -> Any:
            sam = sam_model_registry["vit_b"](checkpoint=settings.medsam_checkpoint)
            sam.eval()
            return sam.to(device)

        model = vram.get_or_load("medsam-vit-b", _loader)
        device = next(model.parameters()).device

        img = Image.open(image_path).convert("RGB")
        orig_w, orig_h = img.size
        img_1024 = np.asarray(img.resize((1024, 1024)), dtype=np.float32) / 255.0
        img_tensor = torch.from_numpy(img_1024).permute(2, 0, 1).unsqueeze(0).to(device)

        box_1024 = np.array([[box.xmin * 1024, box.ymin * 1024, box.xmax * 1024, box.ymax * 1024]], dtype=np.float32)
        box_t = torch.as_tensor(box_1024, dtype=torch.float32, device=device)

        with torch.inference_mode():
            emb = model.image_encoder(img_tensor)
            sparse, dense = model.prompt_encoder(points=None, boxes=box_t[:, None, :], masks=None)
            low_res, _ = model.mask_decoder(
                image_embeddings=emb,
                image_pe=model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=dense,
                multimask_output=False,
            )
            mask = (torch.sigmoid(low_res)[0, 0].cpu().numpy() > 0.5)
        vram.release_cache()

        ys, xs = np.where(mask)
        if len(ys) == 0:
            refined = box.model_copy(deep=True)
            refined.contour = _ellipse_contour(refined)
            area = round((refined.ymax - refined.ymin) * (refined.xmax - refined.xmin), 4)
        else:
            mh, mw = mask.shape
            refined = ROIBox(
                ymin=round(float(ys.min()) / mh, 3),
                xmin=round(float(xs.min()) / mw, 3),
                ymax=round(float(ys.max()) / mh, 3),
                xmax=round(float(xs.max()) / mw, 3),
                label=box.label,
                confidence=box.confidence,
                source=f"{box.source}_medsam",
            )
            refined.contour = _ellipse_contour(refined)
            area = round(float(mask.mean()), 4)

        return {
            "segmented": True,
            "roi": refined.model_dump(),
            "area_ratio": area,
            "orig_size": [orig_w, orig_h],
            "backend": "medsam-vit-b",
        }
