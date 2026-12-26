#!/usr/bin/env python3
"""
Download real multi-view chest X-ray cases (paired Frontal PA + Lateral + Radiology Report)
from the Indiana University Chest X-ray Collection (NIH Open-i).

Primary source: Hugging Face Datasets Server (`ykumards/open-i`) — fast, reliable, zero auth,
includes paired `img_frontal` + `img_lateral` + `indication` / `findings` / `impression` / `Problems`.
Fallback source: Direct NIH Open-i REST API (`openi.nlm.nih.gov/api/search`).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HF_ROWS_API = "https://datasets-server.huggingface.co/rows"
HF_DATASET = "ykumards/open-i"
OPENI_API = "https://openi.nlm.nih.gov/api/search"
OPENI_BASE = "https://openi.nlm.nih.gov"


def _decode_image_field(val: Any, client: httpx.Client) -> bytes | None:
    """Decode base64 image string or fetch Hugging Face image URL into clean PNG bytes."""
    if not val:
        return None
    raw_bytes: bytes | None = None
    if isinstance(val, dict) and val.get("src"):
        resp = client.get(val["src"])
        resp.raise_for_status()
        raw_bytes = resp.content
    elif isinstance(val, str):
        s = val.strip()
        if s.startswith("http://") or s.startswith("https://"):
            resp = client.get(s)
            resp.raise_for_status()
            raw_bytes = resp.content
        else:
            if "," in s and s.startswith("data:image"):
                s = s.split(",", 1)[1]
            raw_bytes = base64.b64decode(s)
    if not raw_bytes:
        return None
    # Re-encode cleanly as PNG for consistent downstream viewing/analysis
    img = Image.open(io.BytesIO(raw_bytes)).convert("L")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _classify_case_tag(problems: str, impression: str, findings: str) -> str:
    """
    Classify Open-i cases using curated MeSH `Problems` labels first so negated
    sentences in normal reports (e.g. 'No focal opacity or effusion') are never misclassified.
    """
    prob = problems.strip().lower()
    if prob == "normal" or (not prob and "no acute" in impression.lower()):
        return "normal"
    if any(k in prob for k in ("nodule", "mass", "granuloma", "lesion", "neoplasm")):
        return "nodule"
    if any(k in prob for k in ("pneumonia", "consolidation", "opacity", "infiltrate", "edema")):
        return "opacity"
    if any(k in prob for k in ("effusion", "atelectasis", "pneumothorax")):
        return "effusion"
    if any(k in prob for k in ("cardiomegaly", "heart", "aorta", "mediastin")):
        return "cardiomegaly"
    return "other"


def _download_from_hf(out_dir: Path, limit: int, require_lateral: bool = True) -> int:
    print(f"Downloading paired PA + Lateral Open-i cases via Hugging Face ({HF_DATASET})...")
    saved = 0
    offset = 0
    batch = 50
    max_scan = max(400, limit * 8)

    # Keep a balanced clinical mix for golden cases + stratified 30-case benchmark
    counts = {"opacity": 0, "nodule": 0, "effusion": 0, "cardiomegaly": 0, "normal": 0, "other": 0}
    max_normal = max(12, limit // 2)
    max_per_pos = max(4, limit // 4)

    with httpx.Client(timeout=30.0, follow_redirects=True, headers={"User-Agent": "medcase-agent/0.1"}) as client:
        while saved < limit and offset < max_scan:
            resp = client.get(
                HF_ROWS_API,
                params={
                    "dataset": HF_DATASET,
                    "config": "default",
                    "split": "train",
                    "offset": offset,
                    "length": batch,
                },
            )
            resp.raise_for_status()
            rows = resp.json().get("rows", [])
            if not rows:
                break
            offset += len(rows)

            for item in rows:
                if saved >= limit:
                    break
                row = item.get("row", {})
                if not row.get("img_frontal"):
                    continue

                problems = str(row.get("Problems") or "")
                indication = str(row.get("indication") or "")
                findings = str(row.get("findings") or "")
                impression = str(row.get("impression") or "")
                tag = _classify_case_tag(problems, impression, findings)

                # Enforce inclusion criteria: paired PA + Lateral with clear clinical MeSH tag
                has_lateral = bool(row.get("img_lateral"))
                if require_lateral and not has_lateral:
                    continue
                if tag == "other":
                    continue
                if tag == "normal" and counts["normal"] >= max_normal:
                    continue
                if tag != "normal" and counts[tag] >= max_per_pos and saved < limit - 4:
                    continue

                try:
                    pa_bytes = _decode_image_field(row.get("img_frontal"), client)
                    lat_bytes = _decode_image_field(row.get("img_lateral"), client) if has_lateral else None
                except Exception:
                    continue
                if not pa_bytes:
                    continue

                case_dir = out_dir / f"OPENI-{saved + 1:03d}"
                case_dir.mkdir(parents=True, exist_ok=True)
                (case_dir / "pa.png").write_bytes(pa_bytes)
                if lat_bytes:
                    (case_dir / "lateral.png").write_bytes(lat_bytes)

                meta = {
                    "uid": str(row.get("uid", saved + 1)),
                    "source": "NIH Open-i Indiana University Chest X-ray Collection (via ykumards/open-i)",
                    "category_tag": tag,
                    "has_lateral": bool(lat_bytes),
                    "problems": problems,
                    "mesh": str(row.get("MeSH") or ""),
                    "indication": indication,
                    "comparison": str(row.get("comparison") or ""),
                    "findings": findings,
                    "impression": impression,
                }
                (case_dir / "openi_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
                counts[tag] += 1
                saved += 1
                print(
                    f"  [{saved}/{limit}] {case_dir.name} | uid={meta['uid']} | tag={tag:<7} | "
                    f"lateral={'yes' if lat_bytes else 'no '} | {problems[:45]}"
                )

    print(f"Downloaded {saved} Open-i cases to {out_dir} (distribution: {counts})")
    return saved


def _download_from_openi_direct(out_dir: Path, limit: int) -> int:
    """Fallback to direct NIH Open-i API (without broken boolean query params)."""
    print(f"Fallback: querying direct NIH Open-i API for up to {limit} cases...")
    headers = {"User-Agent": "medcase-agent/0.1", "Accept": "application/json"}
    params = {"coll": "cxr", "m": 1, "n": min(60, limit * 2)}

    with httpx.Client(timeout=35.0, follow_redirects=True, headers=headers) as client:
        resp = client.get(OPENI_API, params=params)
        resp.raise_for_status()
        if not resp.text.strip().startswith("{"):
            raise RuntimeError(f"NIH Open-i API returned non-JSON body ({resp.status_code}): {resp.text[:120]!r}")
        items = resp.json().get("list", [])

        saved = 0
        for idx, item in enumerate(items):
            if saved >= limit:
                break
            img_rel = item.get("imgLarge") or item.get("imgThumbLarge")
            if not img_rel:
                continue
            img_url = img_rel if img_rel.startswith("http") else f"{OPENI_BASE}{img_rel}"
            try:
                img_resp = client.get(img_url)
                img_resp.raise_for_status()
            except Exception:
                continue
            case_dir = out_dir / f"OPENI-{saved + 1:03d}"
            case_dir.mkdir(parents=True, exist_ok=True)
            (case_dir / "pa.png").write_bytes(img_resp.content)
            problems = str(item.get("Problems") or "")
            meta = {
                "uid": str(item.get("uid", idx)),
                "source": "NIH Open-i Direct API",
                "category_tag": _classify_case_tag(problems, str(item.get("abstract") or ""), ""),
                "has_lateral": False,
                "problems": problems,
                "indication": str(item.get("abstract") or ""),
                "findings": "",
                "impression": "",
            }
            (case_dir / "openi_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            saved += 1
    print(f"Downloaded {saved} Open-i cases via direct API to {out_dir}")
    return saved


def download_openi_cases(out_dir: Path, limit: int = 25) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        saved = _download_from_hf(out_dir, limit=limit)
        if saved > 0:
            return saved
    except Exception as exc:
        print(f"Hugging Face mirror failed ({exc}); trying direct NIH Open-i API...")
    return _download_from_openi_direct(out_dir, limit=limit)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download real NIH Open-i chest X-ray samples (PA + Lateral)")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data" / "openi_samples")
    parser.add_argument("--limit", type=int, default=25)
    args = parser.parse_args()
    download_openi_cases(args.out_dir, limit=args.limit)


if __name__ == "__main__":
    main()
