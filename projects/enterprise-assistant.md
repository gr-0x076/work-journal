# Project: Enterprise Assistant — Grounded Policy Q&A (RAG)

- **Repository:** [`gr-0x076/enterprise-assistant`](https://github.com/gr-0x076/enterprise-assistant)
- **Technologies:** Python, `rank-bm25`, `sentence-transformers` (`all-MiniLM-L6-v2`), NumPy, Groq API (`openai/gpt-oss-20b`), Streamlit, PyPDF2, pytest
- **Status:** V1 Complete (Hand-written core + verified retrieval & guardrail baseline)

---

## 1. Objective

Institutional policy PDFs (here, the 62-page, 23,551-word IITM BS Degree Student Handbook) mix exact acronyms/codes (`DAD`, `DP`, `DS`, `OPPE`, `CGPA`), dense rules, and tables. Naive chat prompts guess policies or mix outdated rules instead of admitting when information is missing.

Enterprise Assistant implements a minimal, framework-free RAG pipeline that answers strictly from handbook excerpts, attaches inline `[p. X]` citations checked against retrieved pages, and abstains when evidence is weak.

---

## 2. Architecture & Design Decisions

```text
PDF (62 pages) → Document objects → Overlapping Chunks (200 words, 40-word overlap; 167 chunks)
                                               │
                                               ▼
Query ─┬─► BM25 (punctuation-aware tokens) ────┼─► Reciprocal Rank Fusion (RRF, k=60)
       └─► all-MiniLM-L6-v2 cosine sim ────────┘        │
                                                        ├─► max dense cosine < 0.40 → Abstain
                                                        ▼
                                                 Top-4 chunks → Groq (temp=0.0)
                                                        │
                                                        ▼
                                         verify_citations() (preserves clean refusals)
                                                        │
                                                        ▼
                                         Answer + expandable Sources & latency (ms)
```

Key engineering choices (and bugs caught while finishing V1):
- **Zero vector-DB / framework bloat:** For ~167 chunks, NumPy matrix multiplication + `BM25Okapi` runs locally in milliseconds with inspectable behavior.
- **Raw dense cosine vs. normalized RRF for abstention:** Early normalization divided RRF scores by `max_score`, pinning `hits[0]["score"]` to `1.0` and making abstention unreachable (`0/4`). Gating on raw dense cosine similarity fixed abstention cleanly.
- **Preserving clean LLM refusals:** Updated `verify_citations()` to detect the explicit refusal sentence before enforcing `[p. X]` citations so valid refusals are preserved and marked `abstained=True`.
- **Single dense query encoding & lazy loading:** Reused the dense similarity array across ranking and cutoff checks inside `retrieve()`, and switched the retriever to lazy initialization in `llm.py`.
- **Fair retrieval evaluation:** Evaluated BM25, Dense, and Hybrid against the full candidate pool with page deduplication before slicing top-5 (`Recall@5`, `MRR@5`).

---

## 3. Verified Baseline Results

Measured with `python eval/eval.py` against `eval/eval_set.json` (11 answerable, 5 unanswerable questions):

| Method | Recall@5 | MRR@5 |
| :--- | :---: | :---: |
| **BM25** | **0.364** | **0.245** |
| Dense (`all-MiniLM-L6-v2`) | 0.273 | 0.132 |
| **Hybrid (RRF)** | **0.364** | **0.245** |

- **Abstention:** `5/5` unanswerable queries abstained at `RETRIEVAL_SCORE_CUTOFF = 0.40` (on this 16-query set, answerable max cosine ranged `0.465–0.665` vs. unanswerable `0.222–0.395`).
- **Tests:** `8 passed` via bare `pytest` (cross-platform paths + `pyproject.toml` `pythonpath`).

---

## 4. Honest Limitations & V1.1 Ideas

- **Small eval set (`n=16`):** The `0.40` cutoff was tuned on a tiny set; expanding to 40–50 verified questions and auditing remaining page labels (`Q1`, `Q3`, `Q5`, `Q8`) is the first V1.1 step.
- **PDF table flattening:** `PyPDF2` merges adjacent table cells (e.g., p. 31 project fee table); migrating to `pypdf`/`pdfplumber` or `PyMuPDF` should improve table Q&A.
- **Single-turn generation:** Chat history is rendered in Streamlit, while each query retrieves independently.
- **Next experiments:** Cross-encoder reranking over top-20 RRF candidates, TOC noise tagging (p. 2), and generation faithfulness evaluation.
