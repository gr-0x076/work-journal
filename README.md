# Work Journal

A minimalist engineering log of my open-source contributions, applied machine learning systems, and software engineering projects.

---

## Open-Source Contributions

Detailed records of upstream bug fixes, numerical investigations, and code reviews:

| ID | Repository | Area / Topic | Status | Log |
| :--- | :--- | :--- | :---: | :---: |
| **OSS-001** | [`scipy/scipy`](https://github.com/scipy/scipy) | `spatial.distance`: `VI` shape validation in Mahalanobis distance | **Merged** ✅ (SciPy 2.0.0) | [Notes](./open-source/scipy/OSS-001-mahalanobis-validation.md) |
| **OSS-002** | [`statsmodels/statsmodels`](https://github.com/statsmodels/statsmodels) | `stats.gof`: Zero count numerical stability in `powerdiscrepancy` | **Merged** ✅ (Statsmodels 0.15.1) | [Notes](./open-source/statsmodels/OSS-002-zero-counts-gof.md) |
| **OSS-003** | [`scipy/scipy`](https://github.com/scipy/scipy) | `ndimage`: Out-of-bounds filter offset in `NI_FILTER_GOTO` | **Merged** ✅ (SciPy 2.0.0) | [Notes](./open-source/scipy/OSS-003-ndimage-filter-bounds.md) |
| **OSS-004** | [`mwaskom/seaborn`](https://github.com/mwaskom/seaborn) | `_base`: Fix phantom points on duplicate indices with missing data | **In Review** 🚀 ([#4040](https://github.com/mwaskom/seaborn/pull/4040)) | [Notes](./open-source/seaborn/OSS-004-duplicate-index-nan.md) |
| **OSS-005** | [`scipy/scipy`](https://github.com/scipy/scipy) | `stats`: Prevent overflow/underflow in `stats.pmean` | **In Review** 🚀 ([#26868](https://github.com/scipy/scipy/pull/26868)) | [Notes](./open-source/scipy/OSS-005-pmean-overflow.md) |
| **OSS-006** | [`arviz-devs/preliz`](https://github.com/arviz-devs/preliz) | `distributions`: PD-preserving `cov`/`tau` sliders in `MvNormal.plot_interactive` | **Closed** (Draft [#742](https://github.com/arviz-devs/preliz/pull/742)) | [Notes](./open-source/preliz/OSS-006-mvnormal-interactive-sliders.md) |
| **OSS-007** | [`arviz-devs/preliz`](https://github.com/arviz-devs/preliz) | `matching`: Standardized moments, excess kurtosis & `z_vals` zero-variance review | **Reviewed (Merged)** 💬 ([#747](https://github.com/arviz-devs/preliz/pull/747)) | [Notes](./open-source/preliz/OSS-007-match-moments-kurtosis-review.md) |
| **OSS-008** | [`matplotlib/matplotlib`](https://github.com/matplotlib/matplotlib) | `scale` / `ticker`: Clamp logit autoscale limits strictly below `1.0` via `nextafter` | **In Review** 🚀 ([#32900](https://github.com/matplotlib/matplotlib/pull/32900)) | [Notes](./open-source/matplotlib/OSS-008-logit-autoscale-overflow.md) |

---

## Applied Machine Learning & First Principles

From-scratch numerical implementations, leak-free validation pipelines, and competitive modeling benchmarks:

| ID | Track / Topic | Focus & Mathematical Core | Validation / Result | Log & Code |
| :--- | :--- | :--- | :---: | :---: |
| **DRL-001** | First Principles | Linear Regression: Moore-Penrose Normal Equations & Vectorized Batch GD | **Passed** ✅ (Matches Sklearn within $10^{-4}$) | [Notes](./applied-ml/DRL-001-linear-regression.md) · [Code](./applied-ml/drills/drill_01_linear_regression.py) |
| **ML-001** | Competitive ML | [Spaceship Titanic](https://www.kaggle.com/c/spaceship-titanic): 10-model GBDT benchmark, transductive groups, luxury ratios | **Local CV: 0.8179** (5-Fold Stratified, CatBoost) | [Notes](./applied-ml/ML-001-spaceship-titanic.md) · [Code](./applied-ml/competitions/spaceship-titanic/my_pipeline.py) |
| **ML-002** | Computer Vision | [Cassava Leaf Disease](https://www.kaggle.com/competitions/cassava-leaf-disease-classification): PyTorch `ConvNeXt-Tiny` progressive `256→384`, `bf16` AMP, label smoothing, 4× TTA | **Private LB: `0.8875`** / Public: `0.8855` *(single-view)* · Local 4× TTA: **`89.50%`** | [Notes](./applied-ml/ML-002-cassava-leaf-disease.md) · [Repo](https://github.com/gr-0x076/cassava-leaf-disease) |

---

## Projects

Technical summaries, architecture notes, and retrospectives for primary projects:

| Project | Focus | Implementation Highlights | Notes |
| :--- | :--- | :--- | :---: |
| **[Examination Management Portal](./projects/exam-management-portal.md)** | Backend / Full-Stack | Solo 4,945-LOC Flask + SQLAlchemy app: 43 routes, 10 ORM models, 3-role RBAC, OpenAPI 3.0.3 *(source private until term ends)* | [Notes](./projects/exam-management-portal.md) |
| **[ContextMesh](https://github.com/gr-0x076/multimodal_rag)** | Multimodal RAG (V1) | Hybrid BM25 + MiniLM RRF, optional SigLIP (`0.50→1.00` visual R@5, starter fixture), two-layer abstention, `19` tests | [Notes](./projects/contextmesh.md) |
| **[Enterprise Assistant](https://github.com/gr-0x076/enterprise-assistant)** | Grounded Policy Q&A (RAG) | Hybrid BM25 + `all-MiniLM-L6-v2` RRF, `[p. X]` citation check, cosine abstention (`5/5`), offline eval (`8` tests) | [Notes](./projects/enterprise-assistant.md) |
| **[ProofGraph](https://github.com/gr-0x076/proofgraph)** | AI Attribution & Auditing | Headless browser extraction, entity ambiguity gate, discrete evidence tiers | [Notes](./projects/proofgraph.md) |
| **[IncidentLens](https://github.com/gr-0x076/incidentlens)** | SRE Memory Agent | Agent memory integration (Hindsight), Groq inference, structured FastAPI backend | [Notes](./projects/incidentlens.md) |
| **[Pulse Incident Engine](https://github.com/gr-0x076/pulse-incident-engine)** | Real-Time Systems | Finite state machine lifecycle, SHA-256 alert deduplication, WebSockets | [Notes](./projects/pulse-incident-engine.md) |

---

*Maintained by [Mohith GR](https://github.com/gr-0x076)*
