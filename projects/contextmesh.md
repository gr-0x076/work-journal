# Project: ContextMesh — Multimodal RAG

- **Repository:** [`gr-0x076/multimodal_rag`](https://github.com/gr-0x076/multimodal_rag)
- **Technologies:** Python, `faster-whisper`, OpenCV, Tesseract OCR, PyMuPDF, `rank-bm25`, `sentence-transformers` (`all-MiniLM-L6-v2`), `google/siglip-base-patch16-224` (optional), Groq API (`openai/gpt-oss-20b` / `qwen/qwen3.8-27b`), Streamlit, pytest
- **Status:** Complete on 9-node starter fixture + 29-node combined dev set (`reel.mp4`), 28 commits, **50 test functions** across 6 test files (next: 20–30 min real talk + slide deck benchmark & independent human annotations)

---

## 1. Objective

Technical reviews and lectures spread answers across spoken audio, video frames/slides, PDFs, and standalone diagrams. Text-only RAG flattens them into disconnected strings, losing timestamps (`MM:SS`), page numbers, visual context, and cross-modal links.

ContextMesh unifies PDFs, images, timestamped speech windows, and scene-change keyframes into one `Evidence` graph (`data/processed/evidence.json`), retrieves across modalities with hybrid BM25 + dense RRF and optional SigLIP scoring, verifies **atomic claims + relationship dependencies + inline citations**, and refuses to guess when evidence is weak.

---

## 2. Key Engineering Upgrades (Prototype → Jan 1, 2027)

- **Fixed silent OCR loss on video frames:** `build_video_evidence()` writes OCR text directly into searchable `content` with explicit `start_s`/`end_s` and `frame_path` metadata.
- **Scene-change keyframe deduplication:** Pairs HSV histogram Bhattacharyya distance (`diff_threshold=0.85`) with downsampled grayscale changed-pixel ratio (`pixel_diff_threshold=0.01`, `min_interval_s=3.0`).
- **Sliding audio windows (`faster-whisper`):** 40s windows with 5s overlap, `vad_filter=True`, CUDA w/ CPU `int8` fallback, and `ffmpeg` decode fallback.
- **Structured `RelationshipStatus` graph edges:** Replaces unverified proximity linking with `verified` / `possible` / `rejected` edge records, indexed temporal (`bisect`) & inverted-entity linking, and query-supported 1-hop expansion (skipping `rejected` edges).
- **Fail-closed atomic claim & relationship verifier (`retrieval/claim_verifier.py`):** Validates evidence IDs, enforces backend relationship checks (minimal connected dependency graphs + `rejected`-pair guard) even if the LLM judge misclassifies an edge, caches semantic calls, reconstructs partial answers, and runs inline citation verification (`retrieval/verify.py`).
- **Two-layer abstention:** Layer 1 gates off-topic queries via raw BM25/dense/visual thresholds; Layer 2 handles in-domain unanswerable queries with exact `REFUSAL_PHRASE`. No canned mock fallbacks in `llm/groq_client.py`.

---

## 3. Verified Evaluations

### A. 9-Node Starter Fixture (`eval/results_visual.json`)

| Config | `audio_only` | `pdf_only` | `visual_diagram` | `cross_modal` | OVERALL R@5 | MRR@5 | Layer-1 Unanswerable Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `transcript_only` | 1.000 | 0.000 | 0.000 | 0.417 | 0.354 | 0.438 | 0.600 (3/5) |
| `hybrid_flat` | 1.000 | 1.000 | 0.500 | 1.000 | 0.875 | 0.875 | 0.600 (3/5) |
| `hybrid_graph` | 1.000 | 1.000 | 0.500 | 1.000 | 0.875 | 0.875 | 0.600 (3/5) |
| `hybrid_graph_visual` (SigLIP) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.900 | 0.600 (3/5) |

### B. 29-Node Combined Dev Set (`eval/eval_set_real.json`, adds 52.8s `reel.mp4`, 30 questions)

| Config | `audio_only` (n=4) | `video_only` (n=5) | `pdf_only` (n=2) | `visual_diagram` (n=3) | `cross_modal` (n=6) | OVERALL R@5 (n=20) | MRR@5 | `all_modalities_recall` (n=6) | `answer_precision` (n=25) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `transcript_only` | 1.000 | 0.000 | 0.000 | 0.000 | 0.472 | 0.342 | 0.475 | 0.000 | 0.400 |
| `hybrid_flat` | 1.000 | 1.000 | 1.000 | 0.667 | 1.000 | **0.950** | **0.900** | **1.000** | 0.760 |
| `hybrid_graph` | 1.000 | 1.000 | 1.000 | 0.667 | 0.917 | 0.925 | 0.875 | 0.833 | 0.760 |
| `hybrid_graph_visual` (SigLIP) | 1.000 | 1.000 | 1.000 | **1.000** | 0.833 | **0.950** | 0.885 | 0.667 | **0.800** |

Layer-1 abstention (all configs): `unanswerable_recall = 0.500 (5/10)`, `false_abstention_rate = 0.000 (0/20)`.

### C. Claim-Verifier Eval (`eval/claim_eval.json`, 66 author-curated cases) & Live Layer-2 Abstention

- **Claim verifier (`openai/gpt-oss-20b`, `eval/claim_results_groq.json`):** `reference_validation_accuracy: 1.000`, `relationship_verification_accuracy: 1.000`, `claim_support_precision: 1.000`, `claim_support_recall: 1.000`, `false_supported_rate: 0.000`, `exact_status_accuracy: 1.000` on the 3-way verdict (`supported` / `uncertain` / `unsupported`; note 1 semantic sub-status mismatch `insuff_11`: `insufficient` → `contradicted`, still `unsupported`). On a partial `openai/gpt-oss-120b` run (44/66 before daily quota), the deterministic backend relationship guard caught `cross_modal_04` even after the LLM falsely returned `entailed`.
- **Live Layer-2 abstention (`qwen/qwen3.8-27b`, `eval/abstention_layer2_results.json`):** **`10/10` combined unanswerable recall** (Layer 1 caught 5/5 off-topic; Layer 2 refused 5/5 in-domain), **`0/4` false abstentions**.
- **Atomic claim decomposition (8 cases):** `parse_success_rate: 0.875 (7/8)`, `fact_group_recall: 0.952 (20/21)`, `fabricated_id_count: 0`, `forbidden_unsupported_leak_count: 0`.
- **Tests:** `50` test functions across 6 files in `tests/` (`test_claim_verifier.py`, `test_relationship_safety.py`, `test_pipeline_upgrades.py`, `test_end_to_end.py`, `test_retrieval_grounding.py`, `test_evaluation_contract.py`).

---

## 4. Honest Limitations & Next Steps

1. **Graph expansion does not yet beat `hybrid_flat` on the 29-node dev set:** generic `possible` entity edges (e.g., sharing `"english"`) pulled nearby frames ahead of direct cross-modal hits (`cross_modal` R@5 `1.000 → 0.917`).
2. **SigLIP visual swap-in trades cross-modal coverage for diagram recall:** `visual_diagram` jumped `0.667 → 1.000`, while `all_modalities_recall` dropped `0.833 → 0.667` when replacing a tail text slot. Rank-based fusion (3rd RRF list) or a dedicated visual slot is the planned fix.
3. **Author-curated benchmark scope:** `claim_eval.json` (66 cases) and `eval_set_real.json` (30 questions) are author-curated — not yet an independent multi-annotator study over 20–30 min technical talks.
4. **Partial-refusal prompt tuning:** Mixed answerable + unanswerable prompts (`decomp_unanswerable_mix`) returned a full refusal instead of emitting the supported half.
