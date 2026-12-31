# Engineering Projects

Architectural summaries, implementation details, and retrospectives for primary projects.

---

### Index

- **[ContextMesh — Multimodal RAG (V1 Baseline)](./contextmesh.md)**
  - **Focus:** Video/audio/PDF/image ingestion, hybrid RRF + optional SigLIP visual retrieval, two-layer abstention, citation checks.
  - **Stack:** Python, `faster-whisper`, OpenCV, Tesseract, PyMuPDF, `rank-bm25`, MiniLM, SigLIP, Groq API, Streamlit, pytest.
  - **Summary:** Refactored hackathon prototype into a verified multimodal pipeline with scene-change keyframes, frame OCR persistence, cross-source temporal linking, and a starter-fixture ablation showing SigLIP recovering mangled diagram OCR (`0.50 → 1.00` visual R@5).

- **[Enterprise Assistant — Grounded Policy Q&A (RAG)](./enterprise-assistant.md)**
  - **Focus:** Hybrid retrieval (BM25 + dense RRF), citation verification, abstention, offline eval.
  - **Stack:** Python, `rank-bm25`, `sentence-transformers`, NumPy, Groq API, Streamlit, pytest.
  - **Summary:** Minimal, framework-free RAG over the 62-page IITM BS Student Handbook with verified `[p. X]` citations, raw cosine abstention (`5/5` unanswerable on `n=16`), and retrieval benchmarking.

- **[ProofGraph — AI Citation & Source Attribution Auditor](./proofgraph.md)**
  - **Focus:** LLM hallucination auditing, entity resolution, web extraction.
  - **Stack:** Python, Playwright/Chromium, NetworkX.
  - **Summary:** Audits LLM-generated claims against cited URLs by extracting source paragraphs, verifying entity alignment, and assigning discrete evidence tiers.

- **[IncidentLens — SRE Post-Mortem Memory Agent](./incidentlens.md)**
  - **Focus:** Agent memory, incident troubleshooting, FastAPI.
  - **Stack:** Python, FastAPI, Hindsight, Groq API.
  - **Summary:** Memory-augmented triage service that indexes past incident post-mortems to provide context-aware troubleshooting advice for active outages.

- **[Pulse Incident Engine — Real-Time Incident Response Platform](./pulse-incident-engine.md)**
  - **Focus:** Real-time state machines, alert deduplication, full-stack systems.
  - **Stack:** Node.js, Express, React, MongoDB, Socket.IO, TanStack Query.
  - **Summary:** Operational command center for incident triage featuring deterministic FSM lifecycle transitions and SHA-256 alert deduplication.
