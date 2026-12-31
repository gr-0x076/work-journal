# Project: ContextMesh — Multimodal RAG (V1 Baseline)

- **Repository:** [`gr-0x076/multimodal_rag`](https://github.com/gr-0x076/multimodal_rag)
- **Technologies:** Python, `faster-whisper`, OpenCV, Tesseract OCR, PyMuPDF, `rank-bm25`, `sentence-transformers` (`all-MiniLM-L6-v2`), `google/siglip-base-patch16-224` (optional), Groq API (`openai/gpt-oss-120b`), Streamlit, pytest
- **Status:** V1 Complete on 9-node starter fixture (next step: evaluate on a real 15–30 min talk + slide PDF)

---

## 1. Objective

Technical reviews and lectures spread answers across spoken audio, video frames/slides, PDFs, and standalone diagrams. Text-only RAG flattens them into disconnected strings, losing timestamps (`MM:SS`), page numbers, visual context, and cross-modal links.

ContextMesh unifies PDFs, images, timestamped speech windows, and scene-change keyframes into one `Evidence` schema (`data/processed/evidence.json`), runs hybrid retrieval + optional SigLIP vision-first scoring, enforces two-layer abstention, and verifies inline citations before returning answers.

---

## 2. Key Engineering Upgrades (Hackathon Prototype → V1)

- **Fixed silent OCR loss on video frames:** `build_video_evidence()` writes OCR text directly into searchable `content` while preserving `timestamp`, `timestamp_s`, and `frame_path` metadata.
- **Scene-change keyframe deduplication:** Pairs HSV histogram Bhattacharyya distance (`diff_threshold=0.85`) with downsampled grayscale changed-pixel ratio (`pixel_diff_threshold=0.01`, `min_interval_s=3.0`). On white-background text slides, changed-pixel ratio separated within-slide noise (`~0.0001`) from slide transitions (`~0.018–0.022`).
- **Sliding audio windows (`faster-whisper`):** 40s windows with 5s overlap and `vad_filter=True` to avoid boundary cuts and silence hallucinations.
- **3-tier generic cross-modal edges:** Replaced the hardcoded 19-word keyword list with temporal overlap (`±6s`, scoped to matching `source` files), surface-cue entity overlap, and dense cosine similarity (`>= 0.55`).
- **Honest LLM layer & single prompt source:** Removed canned mock responses from `llm/groq_client.py`; `retrieval/grounding.py` is the single source of truth for `SYSTEM_PROMPT`, `REFUSAL_PHRASE`, and `UNVERIFIED_PHRASE`, paired with `retrieval/verify.py` (`[file p. X]`, `[file MM:SS]`, `[file]`).
- **Two-layer abstention:** Layer 1 gates off-topic queries via raw BM25/dense/visual thresholds (`min_dense=0.25`, `min_bm25=0.1` w/ `dense>=0.12`, `min_visual=0.15`); Layer 2 handles in-domain unanswerable queries via LLM refusal.

---

## 3. Verified Starter-Fixture Ablation (`eval/results_visual.json`)

Measured offline on the **9-node starter fixture** (`architecture.pdf`, `diagram.png`, `meeting_transcript.json`, synthetic 15s `meeting.mp4`):

| Config | `audio_only` | `pdf_only` | `visual_diagram` | `cross_modal` | OVERALL R@5 | MRR@5 | Offline `abstention_rate` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `transcript_only` | 1.000 | 0.000 | 0.000 | 0.417 | 0.354 | 0.438 | 0.600 (3/5) |
| `hybrid_flat` | 1.000 | 1.000 | 0.500 | 1.000 | 0.875 | 0.875 | 0.600 (3/5) |
| `hybrid_graph` | 1.000 | 1.000 | 0.500 | 1.000 | 0.875 | 0.875 | 0.600 (3/5) |
| `hybrid_graph_visual` (SigLIP) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.900 | 0.600 (3/5) |

- **Key debug finding:** Tesseract OCR mangled low-DPI `diagram.png` text into `#pplication / RedisCache / Dotatase`, dropping text-only hybrid `visual_diagram` recall to `0.500`. Adding lazy-loaded **SigLIP** recovered `diagram_image` directly from pixels (`0.500 → 1.000`, `MRR@5: 0.875 → 0.900`).
- **Why offline abstention is `3/5`:** Layer 1 catches off-topic queries (`capital of France`, `Kubernetes Helm`, `TLS gRPC`), while in-domain unanswerable queries (`AWS RDS pricing`, `ML algorithm to train Redis` with dense cosine up to `0.621`) intentionally pass to Layer 2 LLM refusal.
- **Tests:** `19 passed` (`pytest tests/ -q`), plus cross-source temporal edge isolation check (`talk1.mp4` no longer links to `talk2.mp4`).

---

## 4. Honest Limitations & Next Steps

- **Starter-fixture scope (`9` nodes):** With `top_k=5` over `9` nodes, `hybrid_flat` already retrieves every matching text node (`hybrid_flat == hybrid_graph`). Next step is running the exact same harness on a **real 15–30 min talk `.mp4` + slide PDF** with 20–30 hand-labeled queries to measure graph-expansion lift fairly.
- **Score-scale fusion in `search.py`:** Visual swap-in currently compares raw SigLIP sigmoid probability against MiniLM cosine; switching to rank-based fusion (3rd RRF list) or a dedicated visual slot will calibrate better at scale.
- **Title-case header noise:** Surface-cue `extract_entities()` still picks up generic slide header words (`Layer`, `Analysis`, `Strategy`) worth auditing on larger decks.
