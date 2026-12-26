# Technical brief for Stage 1 proposal slides (Scenario 9)

> **Purpose:** Single source of truth for non-tech teammates building the English `.pptx` proposal and 3–5 min demo video script.
> **Rule:** Only state facts verified in this document. Never claim features from **Phase 2** as already implemented in **v1**, and wait for the Colab 30-case GPU run before filling `[TBD]` metric cells.

---

## 1. Track & problem scope (v1 — strictly Scenario 9)

- **Competition track:** Healthcare & Wellness Track — **Scenario 9: Case-level diagnosis of multi-modal and multi-view medical imaging**
- **Product display name:** `[Replace with finalized name — controlled by 1 env var APP_NAME]`
- **Core problem:** Real clinical diagnosis requires synthesizing multiple views (PA + Lateral CXR), longitudinal priors, cross-modal imaging (multi-window Chest CT), and pathology/lab records. Existing single-image AI tools miss lesions hidden on one view, cannot verify contradictions across modalities, and waste compute by loading irrelevant historical studies.
- **Core solution (1-sentence pitch for slides):**
  > An on-premise, evidence-grounded thoracic diagnostic AI agent that selectively retrieves only clinically necessary views and modalities, verifies cross-modal consistency with a 2-tier engine, and enforces physician sign-off before releasing bilingual (English / Hong Kong Cantonese) patient summaries.

---

## 2. Datasets & clinical knowledge sources

All visual diagnostic data is **public, open-access, and de-identified** (zero patient PII, aligned with Hong Kong PDPO Cap. 486):

| Data modality | Official dataset name | Source / citation | Role in our system |
| :--- | :--- | :--- | :--- |
| **Chest X-rays (PA + Lateral + Reports)** | **NIH Open-i** (Indiana University Chest X-ray Collection) | National Library of Medicine (NLM) / `ykumards/open-i` | Real paired PA + Lateral CXRs for 3 showcase cases (`CASE-001`–`CASE-003`) and 30-case stratified GPU benchmark (20 unmodified real cases + 10 conflict stress-test cases, fixed `seed=42`). |
| **3D Chest CT (Raw Hounsfield Units)** | **TCIA LIDC-IDRI** (Lung Image Database Consortium) | The Cancer Imaging Archive / `MedOtter/LIDC-IDRI` | Real 3D thoracic CT slices in native Hounsfield Units (HU) with multi-radiologist consensus nodule masks: confirmed solid nodule (`CASE-002`) and nodule-free aerated lung (`CASE-003` + conflict benchmark). Supports real-time Lung / Mediastinal / Bone windowing. |
| **Histopathology (H&E)** | **LC25000** (Lung & Colon Cancer Histopathological Dataset) | Borkowski et al., arXiv:1912.12142 (`lung_aca` class) | Real 20× H&E lung adenocarcinoma biopsy patch (`CASE-002`) for imaging–pathology concordance verification. |
| **Clinical guidelines (RAG)** | **Curated thoracic guideline base (5 references)** | Fleischner Society 2017; ACR Appropriateness Criteria (Acute Respiratory Illness, Hemoptysis); RSNA Thoracic Superimposition Best Practice; HK PDPO Cap. 486 | Grounded guideline citations retrieved dynamically during escalation (`query_clinical_guideline`). |

**Honest provenance disclosure (put as a small footnote on the Evaluation slide):**
- Structured venous lab markers (`WBC`, `CRP`, `Procalcitonin` in `CASE-003`) and unrelated distractor exam placeholders (old ECG, abdominal/renal/thyroid ultrasound, extremity X-ray) are **curated clinical test fixtures** used to benchmark selective retrieval and cross-modal conflict handling. All diagnostic CXR, CT, and H&E images come from the real public medical datasets above.

---

## 3. System architecture & AI model stack (5 open-weight local models)

Designed as a **hospital LAN on-premise AI server** (doctors access via browser on standard clinic PCs; zero patient images leave the hospital network):

| Component | Model / framework | Exact role | Runtime footprint |
| :--- | :--- | :--- | :--- |
| **Agent orchestration** | **LangGraph** (`planner → executor → verifier → reporter`) | Cyclic state machine with conditional selective retrieval loop (stops early once sufficient consensus is reached). | CPU |
| **Tool protocol** | **3 FastMCP servers** (`retrieval`, `vision`, `verification`) | Decoupled tool interfaces (`list_patient_studies` metadata-only first, `fetch_imaging_view`, `fetch_ct_slice`, `fetch_pathology_or_lab`, vision/verifier tools). | Shared `VRAMManager` |
| **Orchestrator LLM** | **Qwen3-8B** (local via Ollama; `qwen3:14b` optional on A100) | Clinical planning, evidence-grounded report synthesis, and physician follow-up Q&A (`POST /api/cases/{id}/chat`). | ~5.2 GB VRAM |
| **Specialist medical VLM** | **Google MedGemma-1.5-4B-it** (4-bit NF4 on 16–24 GB GPUs) | Reads CXR (PA/Lateral/Prior), windowed CT slices, and H&E pathology patches; emits structured clinical findings & lesion ROI proposals. | ~3.5 GB VRAM |
| **CXR classifier + explainability** | **TorchXRayVision DenseNet-121** + **Grad-CAM** | Multi-pathology chest X-ray screening probabilities + visual attention heatmap & seed bounding box. | ~0.3 GB VRAM |
| **Lesion segmentation** | **MedSAM ViT-B** (with CT lung-nodule blob fallback) | Refines bounding box into an anatomical lesion contour overlay (`ROI & contour` toggle on viewer). | ~0.5 GB VRAM |
| **Tier-1 cross-modal verifier** | **Microsoft BiomedCLIP** (`PubMedBERT-256 + ViT-B/16`) | Computes relative image–text margin (`sim_positive − sim_normal`) per retrieved image on CPU (`0 GB VRAM` in low-VRAM mode). | CPU (0 GB VRAM) |

- **Peak GPU VRAM (low-VRAM on-premise profile):** ~10–12 GB (fits a single hospital workstation GPU such as RTX 4080/5080 16 GB or cloud L4 24 GB; no external paid LLM APIs required).

---

## 4. Mapping to the 6 official Scenario 9 evaluation criteria

Use this table directly on the **"Alignment with evaluation criteria"** slide:

| # | Official Scenario 9 criterion | How our system solves & proves it |
| :--- | :--- | :--- |
| 1 | **Diagnostic accuracy** | Multi-view (PA + Lateral), longitudinal (Prior CXR), and multi-modal (CT + Pathology) synthesis evaluated on a 30-case stratified cohort (`seed=42`) vs. Single-view PA and All-at-once baselines. |
| 2 | **Report quality** | Structured clinical report (findings, impression, differentials, guidelines), physician editable draft before sign-off (preserving original AI draft in audit log), plus physician-unlocked Patient Summary PDF in English, HK Cantonese (`廣東話 · 香港繁體`), or Bilingual with QR code. |
| 3 | **Accuracy & completeness of evidence retrieval** | Inspects metadata-only study index first (`0 pixels loaded`), then selectively opens only clinically indicated exams while skipping irrelevant distractors (ECG, extremity XR, abdominal/thyroid/renal US). |
| 4 | **Cross-modal consistency** | **2-tier verifier:** Tier 1 BiomedCLIP relative margins + Tier 2 clinical authority hierarchy (`Pathology > CT > Lateral CXR > Lab > Frontal PA CXR`; normal historical prior confirms acute onset rather than false conflict). |
| 5 | **Evidence support capability** | Inline clickable citations (`[E1]`, `[E2]`, `[E3]`), Grad-CAM heatmaps, MedSAM lesion contours gated to the exact CT lesion slice, side-by-side `Compare prior`, and evidence-grounded physician Q&A. |
| 6 | **Tool invocation efficiency** | Live telemetry tracks studies opened vs. skipped, tool calls, latency, peak VRAM, and estimated visual token savings (`~45–70%` vs. all-at-once loading). |

---

## 5. Three golden showcase cases (for Demo Video 3–5 min)

1. **`CASE-001` — Multi-view + longitudinal pneumonia (`SUPPORTED`):**
   - Opens **3/6** studies (PA CXR, Lateral CXR, Prior PA `-6m`); skips 3 distractors (ECG, Foot XR, Abdominal US).
   - Shows `Compare prior` side-by-side confirming acute interval onset + normal prior is NOT falsely flagged as a conflict.
2. **`CASE-002` — Multi-modal pulmonary nodule / adenocarcinoma (`SUPPORTED`):**
   - Opens **3/6** studies (PA CXR → real LIDC-IDRI Chest CT across Lung/Mediastinal/Bone windows → real LC25000 H&E biopsy); skips 3 distractors.
   - Retrieves Fleischner 2017 & ACR Hemoptysis guidelines; highlights lesion contour on the exact CT slice plane.
3. **`CASE-003` — Cross-modal conflict safety showcase (`CONFLICTING`):**
   - Preliminary PA shadow is refuted by Lateral CXR + clear LIDC-IDRI Chest CT + normal WBC/CRP (opens **4/6**, skips 2 distractors).
   - Triggers red **Cross-modal conflict alert**, **locks patient PDF (`HTTP 403`)**, and enforces a **mandatory conflict resolution note (`HTTP 422` if blank)** before physician sign-off unlocks the English / Cantonese PDF + QR code.

---

## 6. Benchmark results (fill right after Colab Cell 7 finishes)

- **Protocol:** Deterministic stratified sampling (`seed=42`), strict inclusion criteria (paired PA + Lateral + clear MeSH tag, zero report-text leakage into patient history):
  - **20 unmodified real NIH Open-i cases** (10 stratified pathology across opacity, nodule, effusion, cardiomegaly + 10 normal)
  - **10 controlled cross-modal conflict stress-test cases** (real positive Open-i PA + real normal Lateral + real normal LIDC-IDRI CT + normal WBC/CRP)
- **3-way ablation table (replace `[TBD]` from `benchmark_outputs/summary.json`):**

| Configuration | Diagnostic accuracy (%) | Retrieval completeness (%) | Conflict recall (%) | Avg studies opened | Avg token savings (%) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Single-view PA baseline | `[TBD]` | `[TBD]` | `[TBD]` | `1.00` | `[TBD]` |
| All-at-once VLM baseline | `[TBD]` | `100.0` | `[TBD]` | `[TBD]` | `0.0` |
| **On-demand agent (+ 2-tier verifier)** | **`[TBD]`** | **`[TBD]`** | **`[TBD]`** | **`[TBD]`** | **`[TBD]`** |

- **Ready-to-insert charts (saved automatically in Drive `benchmark_outputs/`):**
  - `accuracy_and_retrieval.png`
  - `conflict_detection.png`
  - `efficiency_savings.png`
- **Honest error analysis:** Summarize failure cases directly from `benchmark_outputs/failure_analysis.json`.

---

## 7. Compliance, safety & clear v1 vs. Phase 2 boundary

### Already implemented in v1 (safe to demo & claim)
- Automatic **PDPO de-identification check** (regex scanner for HKID, phone, email, DOB) + append-only immutable `audit.jsonl` logging AI draft, physician overrides, follow-up Q&A, sign-off, and PDF exports.
- **Human-in-the-loop hard gate:** Patient PDF is strictly blocked (`403`) until a licensed physician signs off; conflict cases block sign-off (`422`) without an explicit resolution note; post-sign-off edits invalidate approval until re-signed.
- **On-premise privacy architecture:** All 5 models run locally on one hospital LAN GPU server; zero external cloud inference required.

### Explicitly Phase 2 / Roadmap (DO NOT claim as built in v1!)
- **Local Cantonese/English voice dictation (`SenseVoiceSmall`, ~254 MB on-premise ASR):** Planned Phase 2 UX add-on hosted on the same hospital LAN server (requires hospital HTTPS/TLS certificate; excluded from v1 to avoid cloud Web Speech PDPO leaks and keep v1 focused on Scenario 9).
- **Direct Hospital Authority PACS / DICOMweb / FHIR EHR integration & multi-organ expansion** (neuro, abdominal, MSK imaging).
- **Prospective multi-reader radiologist validation study** in a Hong Kong clinical setting.
