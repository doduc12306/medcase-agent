# Technical Plan — Case-Level Multi-Modal Medical Imaging Agent (Scenario 9)

> **Scope:** Hong Kong AI Agents Challenge — Healthcare & Wellness Track, **Scenario 9: Case-level Diagnosis of Multi-modal and Multi-view Medical Imaging**.
> **Naming:** Product brand name is configurable via `APP_NAME` in `.env` (default placeholder: `MedCase Agent`).

---

## 1. Core Architectural Pillars

1. **On-Demand Selective Retrieval:** The agent begins strictly from anonymized clinical history and study metadata (`list_patient_studies`), fetching only relevant imaging views, CT slices, prior studies, or pathology/lab evidence step-by-step instead of loading all case files upfront.
2. **2-Tier Cross-Modal Consistency Engine:**
   - **Tier 1 (Quantitative):** `BiomedCLIP` relative margin (`sim(image, positive_finding) - sim(image, normal_baseline)`) per retrieved image.
   - **Tier 2 (Clinical-Hierarchy Reconciliation):** Weighted consistency across modalities (`Pathology / CT > PA + Lateral CXR > PA CXR & Symptoms`) yielding `SUPPORTED`, `CONFLICTING` (with explicit conflicting evidence pairs), or `INSUFFICIENT_EVIDENCE`.
3. **Human-in-the-Loop Clinical Safety & PDPO Readiness:**
   - Runs fully on a single GPU (Colab Pro L4 24GB / A100 40GB for development & benchmarking; WSL2 Ubuntu on single 16GB RTX 5080 with `LOW_VRAM_MODE=true` keeping Peak VRAM <= 12 GB for on-premise PDPO deployment).
   - Patient PDF export is strictly locked (`HTTP 403`) until physician approval (`POST /api/cases/{id}/approve`).
   - When `has_conflict_alert=True`, approval **mandates** a non-empty `conflict_resolution_note` recorded in the audit trail.
   - UI & physician reports are in **English**; patient-facing PDF reports support user-selectable **English**, **Cantonese (Traditional Chinese — Hong Kong, `yue-hk`)**, or **Bilingual (`en + yue-hk`)**, with QR verification code.

---

## 2. Runtime Modes (`.env` -> `RUNTIME_MODE`)

| Mode | Hardware Target | Purpose |
| :--- | :--- | :--- |
| `mock` | CPU only (0 GB VRAM) | Local development, `pytest`, offline demo replay fallback |
| `colab` | Google Colab Pro (Linux, L4 24GB / A100 40GB) | Primary GPU dev, live tunnel demo (`cloudflared`), 20-50 case benchmark |
| `local-gpu` | Single 16GB GPU (e.g., RTX 5080 via WSL2 Ubuntu) | 100% On-Premise PDPO verification (`LOW_VRAM_MODE=true`, Peak VRAM <= 12 GB) |
| `hybrid` | CPU/Local vision + OpenAI-compatible LLM API | Testing real LLM orchestration on machines without a local GPU |

---

## 3. Model Allocation & Shared `VRAMManager`

All 3 FastMCP servers (`retrieval_server`, `vision_server`, `verification_server`) invoke models through a **single shared `ModelRegistry` / `VRAMManager`** so CUDA contexts are never duplicated across tool servers.

| Component | Model / Library | Target Device (`colab` / `local-gpu`) | Role |
| :--- | :--- | :--- | :--- |
| **Orchestrator** | `qwen3:8b` via Ollama *(or `qwen3:14b` on A100 40GB / OpenAI-compatible API)* | GPU (~5.2 GB) or API | Plans selective retrieval and synthesizes evidence-grounded reports |
| **Medical VLM** | `google/medgemma-1.5-4b-it` *(4-bit NF4 ~3.5 GB; or `bf16` ~8.5 GB on A100)* | GPU (~3.5 GB 4-bit / ~8.5 GB bf16) | Analyzes CXR (including longitudinal), windowed CT slices (with ROI boxes), and pathology patches |
| **CXR Classifier + Heatmap** | `TorchXRayVision` (`densenet121-res224-all`) + Grad-CAM | GPU (~0.3 GB) or CPU | 18 thoracic pathology probabilities + Grad-CAM heatmap & seed ROI box |
| **Lesion Segmenter** | `MedSAM` (ViT-B) | GPU (~0.8 GB) or CPU | Refines lesion contour from CXR Grad-CAM box or CT VLM/blob candidate box |
| **Cross-Modal Scorer** | `BiomedCLIP` (`PubMedBERT_256-vit_base_patch16_224`) | **CPU** in `LOW_VRAM_MODE` (0 GB VRAM) / GPU on A100 | Computes relative image-text margin for verification |
| **CT Windowing & Guideline RAG** | `SimpleITK` / `pydicom` / `nibabel` + local JSON index (FAISS/BM25) | CPU (0 GB VRAM) | HU windowing (`Lung`: WL -600/WW 1500, `Mediastinal`: WL 40/WW 400, `Bone`: WL 300/WW 1500) + Fleischner/ACR/RSNA retrieval |

---

## 4. Three Golden Cases & Transparent Data Strategy

- **`CASE-001` (Multi-view + Longitudinal):** Persistent cough & dyspnea -> PA CXR shows right lower lobe opacity -> selectively fetches Lateral CXR + Prior CXR (6 months ago) -> confirms new interval consolidation (`SUPPORTED`).
- **`CASE-002` (Multi-modal: CXR + CT + Pathology):** Smoker with hemoptysis & weight loss -> PA CXR shows suspicious pulmonary nodule -> queries Fleischner guideline -> fetches CT slices (Lung & Mediastinal windows) + Pathology histopathology -> confirms primary lung adenocarcinoma (`SUPPORTED`).
- **`CASE-003` (Cross-Modal Conflict — Safety Showcase):** History + PA CXR suggest possible lower-zone pneumonia, **but** Lateral CXR + Lung-window CT + normal WBC/CRP confirm anatomical superimposition (normal lung parenchyma) -> triggers red **`CONFLICTING`** alert requiring physician resolution note.

### Data Provenance Disclosure
- Each golden case contains **6 studies in metadata** (including unrequested distractor studies) so selective retrieval savings (`studies_fetched / studies_total`) are measured faithfully.
- **Golden Cases:** Constructed from open real medical imaging datasets (**NIH Open-i** PA/Lateral CXRs and **TCIA / TCGA-LUAD** pre-sliced CT + pathology patches) and transparently labeled as *"Curated multi-source demonstration case"* (with synthetic medical phantoms provided as immediate local placeholders before downloading real datasets via `scripts/download_openi_sample.py`).
- **Benchmark (20-50 cases):** Primary accuracy & efficiency metrics run on unmodified real **NIH Open-i** cases; conflict-detection recall runs on a **Controlled Conflict Stress-test** subset where a known normal modality/view is intentionally paired against a positive finding.

---

## 5. Temporary UI & Clean API Boundary

- Backend exposes clean REST + SSE endpoints (`/api/health`, `/api/cases`, `/api/cases/{id}/run`, `/api/assets/{case_id}/{asset_id}`, `/api/cases/{id}/approve`, `/api/cases/{id}/patient-pdf`, `/api/cases/{id}/audit`).
- Temporary viewer is a single zero-dependency plain HTML/JS page (`backend/static/index.html`) served directly by FastAPI — easy to launch in 1 command locally or via Colab `cloudflared`, and trivially replaceable when the official UI design is ready.
