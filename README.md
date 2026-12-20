# MedCase Agent

Case-level multi-modal and multi-view medical imaging diagnostic agent built for **Scenario 9** (Healthcare & Wellness Track, Hong Kong AI Agents Challenge).

> The display name is configured via `APP_NAME` in `.env` so it can be updated in one line once finalized.

## Key Capabilities

- **On-Demand Selective Retrieval:** Inspects clinical history + study metadata first (`list_patient_studies`), then selectively fetches only needed views/modalities/prior exams.
- **3 Modular FastMCP Servers:** `retrieval_server`, `vision_server`, and `verification_server` backed by a single shared `VRAMManager` to prevent duplicated GPU contexts.
- **CT Windowing + Multi-Source ROI Grounding:** Supports real HU windowing (`Lung`, `Mediastinal`, `Bone`) and lesion localization across CXR (`TorchXRayVision` + Grad-CAM + `MedSAM`) and CT (`MedGemma` box / lung-blob fallback + `MedSAM`).
- **2-Tier Cross-Modal Verifier:** Combines `BiomedCLIP` relative margins with clinical-hierarchy reconciliation (`Pathology / CT > PA+Lateral CXR > PA CXR & Symptoms`) to catch contradictions (`CONFLICTING`).
- **Human-in-the-Loop Clinical Safety:** Locks patient PDF export (`HTTP 403`) until physician sign-off (`POST /api/cases/{id}/approve`). Conflict cases require a mandatory `conflict_resolution_note`.
- **Selectable Patient PDF Languages:** English (`en`), Hong Kong Cantonese / Traditional Chinese (`yue-hk`), or Bilingual (`bilingual`) with embedded QR code.

## Quick Start (Local CPU / `mock` mode)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Prepare the 3 Golden Cases (instant local synthetic phantoms, or merge Open-i images)
python scripts/prepare_golden_cases.py

# Run test suite
pytest -v

# Start API + temporary minimal HTML viewer
uvicorn backend.api.main:app --reload --port 8000
# Open http://127.0.0.1:8000
```

## Running on Google Colab Pro (L4 24GB / A100 40GB)

Open `notebooks/colab_pro_benchmark.ipynb` in Google Colab Pro to:
1. Mount Google Drive for persistent Hugging Face model caching.
2. Run real GPU inference (`Qwen3-8B` via Ollama + `MedGemma-1.5-4B-it` + `TorchXRayVision` + `MedSAM` + `BiomedCLIP`).
3. Expose the live FastAPI + HTML viewer via `cloudflared` tunnel.
4. Execute the multi-case benchmark (`scripts/run_benchmark.py`) and export CSV + PNG charts.
# medcase-agent
