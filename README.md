# Task 2: Content-Based Restaurant Recommendation System

**Cognifyz Technologies — Machine Learning Internship Program**

An audited, leakage-free **content-based restaurant recommendation ML prototype** matching diners by cuisine tags, ordinal price tier, budget, city/country filters, dining services (`Has Online delivery`, `Has Table booking`), and Bayesian credibility ratings.

> **Scientific Scope Disclosure**: `Dataset .csv` contains restaurant catalog metadata and aggregate ratings—it has **no real user click, booking, or post-recommendation relevance logs**. Consequently:
> - `Cuisine_Hit_Rate@10` measures query preference self-consistency, and `Proxy_NDCG@10` evaluates ranking against an internal rule oracle (**Protocol A**).
> - **Protocol B** tests non-circular country-consistent masked-cuisine retrieval on unseen validation items (`val_idx`). For each sampled anchor, it selects one eligible cuisine cue using a deterministic, order-independent least-used-cuisine procedure with seeded tie-breaking and stable Restaurant ID ordering; cue counts are reported. Every model receives the same cue, anchor, and country-scoped candidate pool. Canonical_Brand cluster-bootstrap 95% confidence intervals are reported, with paired deltas against the `popularity`, `simple_tfidf`, and `sklearn` baselines. Its anchors are restricted to held-out rows with at least two cuisine tags, `Is_Rated == 1`, aggregate rating at least 3.5, and at least `max(2, min(k + 1, 5))` validation rows from the same country. It excludes single-cuisine, lower-rated, and unrated anchors, so it does not represent the complete catalog.
> - Keras quality regression is reported separately from ranking. Price-head RMSE/MAE is measured on held-out rows after zeroing the full price feature block; it describes masked-input price inference from non-price catalog attributes, not a user-preference or ranking metric.
> - `weights` in `UserPreferences` configures only the **Scikit-Learn** weighted multi-criteria engine; neural and baseline engines run distinct fixed ranking strategies (disclosed in `last_query_meta_`).
> - The source currency labels contain known ambiguities: the generic `Dollar($)` label spans multiple countries, and the Philippines country group is labelled `Botswana Pula(P)`. See [DATA_AUDIT_REPORT.md](DATA_AUDIT_REPORT.md). Do not claim cross-country monetary comparability from these labels until currency partitioning is corrected.
> - A human-evaluation protocol and blank anonymized response template are provided, but no human study has been conducted and no participant data is included.

**Artifact-versus-notebook provenance:** The empirical values above are emitted by the committed, end-to-end notebook execution. `artifacts/metadata.json` separately records the training and validation diagnostics for the currently shipped, prebuilt deployment bundle. Those values can differ because the bundle is a separately built artifact; do not treat the two records as one run or combine their metrics. Rebuild the bundle and regenerate its metadata whenever a new artifact is intended to replace the deployed one.

---

## Repository Files

| File | Role |
| :--- | :--- |
| [`restaurant_recommender.py`](restaurant_recommender.py) | Single source of truth: leakage-free preprocessing, `UserPreferences` validation, five ranking strategies, budget/location filters, partial-query training/evaluation, Protocol A/B, brand-disjoint and multi-seed evaluation, warmed latency, prior sensitivity, and versioned SHA-256 `save()`/`load()`. |
| [`demo_app.py`](demo_app.py) | Hardened HTTP REST API & single-page UI (DOM `textContent` XSS-safe rendering, 64 KB body limit `413`, strict JSON bool/dict checks `400`, `Content-Type` enforcement `415`, `/api/docs`, localhost default binding). |
| [`streamlit_app.py`](streamlit_app.py) | Additional interactive UI. Loads and checksum-verifies the trusted six-file bundle; it never trains models on app startup. |
| [`scripts/build_artifacts.py`](scripts/build_artifacts.py) | One-time artifact builder with immediate reload and integrity verification. |
| [`artifacts/`](artifacts/) | Versioned, checksummed bundle required by the Streamlit deployment (six model/catalog files plus metadata). |
| [`Task_2_Restaurant_Recommendation.ipynb`](Task_2_Restaurant_Recommendation.ipynb) | Jupyter & Google Colab report importing directly from `restaurant_recommender.py`; includes field-level data-quality/domain audits, per-model weakest-persona diagnostics, Protocol A/B, balanced-cue distributions, and reproducibility checks. Re-run all cells for current metrics. |
| [`DATA_AUDIT_REPORT.md`](DATA_AUDIT_REPORT.md) | Raw 9,551 × 21 field audit, numeric-domain checks, GPS sentinel counts, encoding artifacts, and documented currency-data limitations for the committed dataset checksum. |
| [`Task_2_Restaurant_Recommendation_Presentation.pptx`](Task_2_Restaurant_Recommendation_Presentation.pptx) | 11-slide technical & executive presentation generated directly from live benchmark runs. |
| [`tests/test_recommender.py`](tests/test_recommender.py) | Automated `pytest` coverage for evaluation, API security, recommendation behavior, and three Streamlit preference combinations. |
| [`HUMAN_EVALUATION_PROTOCOL.md`](HUMAN_EVALUATION_PROTOCOL.md) / [`human_evaluation_template.csv`](human_evaluation_template.csv) | Voluntary, privacy-conscious human evaluation protocol and blank response template; no participant responses are fabricated or committed. |
| [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | GitHub Actions workflow running Ruff lint, SHA-256 dataset check, `pytest-cov` (`--cov-fail-under=80`), and full end-to-end Jupyter notebook execution. |
| [`requirements.txt`](requirements.txt) / [`requirements-dev.txt`](requirements-dev.txt) / [`requirements-lock.txt`](requirements-lock.txt) | Runtime dependencies, development/lint/notebook tools, and exact `pip freeze` lockfile. |
| [`Dataset .csv`](Dataset%20.csv) | Included benchmark catalog (`9,551` rows; SHA-256: `a6dd60a62021bf7e227a7998eb242b40e11b1919c0eb7d4039b1893c541bf33d`). |

---

## Setup, Linting, Tests & Serving

### 1. Reproducible Installation
```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1

# Exact locked environment (reproducible Linux/Windows CPU setup)
pip install -r requirements-lock.txt

# Or core runtime / dev extras
pip install -r requirements-dev.txt
```

### 2. Run Quality Gates & Benchmarks
```powershell
# Static linting
ruff check restaurant_recommender.py demo_app.py streamlit_app.py feedback_store.py scripts tests

# Full verification & coverage suite
pytest -v --cov=restaurant_recommender --cov=demo_app --cov=feedback_store --cov-report=term-missing

# Full benchmark (Protocol A, country Protocol B w/ brand-clustered 95% CIs, partial-query profiles, brand split, seeds, latency, prior sweep) & save verified v2.1 bundle
python restaurant_recommender.py --epochs 20 --benchmark --save-dir artifacts
```

### Streamlit UI
The repository includes a previously trained, checksum-verified bundle in `artifacts/`. Install the exact environment from `requirements-lock.txt`, then launch the UI:
```powershell
streamlit run streamlit_app.py
```
The UI offers cuisine and price-tier preferences, budget and country filters, service filters, five ranking strategies, ranked restaurant details, and explanations tied to the selected strategy's actual score components. Unknown original costs are excluded from budget-qualified results unless estimated costs are explicitly enabled.
