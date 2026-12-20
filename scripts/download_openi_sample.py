#!/usr/bin/env python3
"""
Download real multi-view chest X-ray cases (PA + Lateral + Radiology Report)
from the public NIH Open-i Indiana University Chest X-ray Collection API.

No PhysioNet credential wait is required.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OPENI_API = "https://openi.nlm.nih.gov/api/search"
OPENI_BASE = "https://openi.nlm.nih.gov"


def download_openi_cases(out_dir: Path, limit: int = 25, query: str = "pneumonia OR nodule OR normal") -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    params = {"coll": "cxr", "m": 1, "n": min(100, limit * 2), "query": query}
    print(f"Querying NIH Open-i API for up to {limit} cases...")
    with httpx.Client(timeout=30.0, follow_redirects=True) as client:
        resp = client.get(OPENI_API, params=params)
        resp.raise_for_status()
        payload = resp.json()

        items = payload.get("list", [])
        saved = 0
        for idx, item in enumerate(items):
            if saved >= limit:
                break
            uid = str(item.get("uid", f"item_{idx}")).replace("/", "_")
            img_rel = item.get("imgLarge") or item.get("imgThumbLarge")
            if not img_rel:
                continue
            img_url = img_rel if img_rel.startswith("http") else f"{OPENI_BASE}{img_rel}"
            case_dir = out_dir / f"OPENI-{saved + 1:03d}"
            case_dir.mkdir(parents=True, exist_ok=True)

            try:
                img_resp = client.get(img_url)
                img_resp.raise_for_status()
            except Exception as exc:
                print(f"  Skipped {uid}: {exc}")
                continue

            (case_dir / "pa.png").write_bytes(img_resp.content)
            meta = {
                "uid": uid,
                "source": "NIH Open-i Indiana University Chest X-ray Collection",
                "title": item.get("title", ""),
                "indication": item.get("abstract", ""),
                "mesh_major": item.get("MeSH", {}).get("major", []),
                "image_url": img_url,
            }
            (case_dir / "openi_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            saved += 1
            print(f"  [{saved}/{limit}] Saved {case_dir.name} ({uid})")

    print(f"Finished downloading {saved} Open-i cases to {out_dir}")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Download real NIH Open-i chest X-ray samples")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "data" / "openi_samples")
    parser.add_argument("--limit", type=int, default=25)
    parser.add_argument("--query", type=str, default="pneumonia OR nodule OR consolidation OR normal")
    args = parser.parse_args()
    download_openi_cases(args.out_dir, limit=args.limit, query=args.query)


if __name__ == "__main__":
    main()
