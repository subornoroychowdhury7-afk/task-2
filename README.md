# Task 2: Content-Based Restaurant Recommendation System

**Cognifyz Technologies — Machine Learning Internship Program**

An audited, leakage-free **content-based restaurant recommendation ML prototype** matching diners by cuisine tags, ordinal price tier, budget, city/country filters, dining services (`Has Online delivery`, `Has Table booking`), and Bayesian credibility ratings.

> **Scientific Scope Disclosure**: `Dataset .csv` contains restaurant catalog metadata and aggregate ratings—it has **no real user click, booking, or post-recommendation relevance logs**. Consequently:
> - `Cuisine_Hit_Rate@10` measures query preference self-consistency, and `Proxy_NDCG@10` evaluates ranking against an internal rule oracle (**Protocol A**).
> - **Protocol B** tests non-circular country-consistent masked-cuisine retrieval on unseen validation items (`val_idx`). For each sampled anchor, it selects one eligible cuisine cue using a deterministic, order-independent least-used-cuisine procedure with seeded tie-breaking and stable Restaurant ID ordering; cue counts are reported. Every model receives the same cue, anchor, and country-scoped candidate pool. Canonical_Brand cluster-bootstrap 95% confidence intervals are reported, with paired deltas against the `popularity`, `simple_tfidf`, and `sklearn` baselines. Its anchors are restricted to held-out rows with at least two cuisine tags, `Is_Rated == 1`, aggregate rating at least 3.5, and at least `max(2, min(k + 1, 5))` validation rows from the same country. It excludes single-cuisine, lower-rated, and unrated anchors, so it does not represent the complete catalog.
> - Keras quality regression is reported separately from ranking. Price-head RMSE/MAE is measured on held-out rows after zeroing the full price feature block; it describes masked-input price inference from non-price catalog attributes, not a user-preference or ranking metric.
> - `weights` in `UserPreferences` configures only the **Scikit-Learn** weighted multi-criteria engine; neural and baseline engines run distinct fixed ranking strategies (disclosed in `last_query_meta_`).
> - A human-evaluation protocol and blank anonymized response template are provided, but no human study has been conducted and no participant data is included.


**Artifact-versus-notebook provenance:** The empirical values above are emitted by the committed, end-to-end notebook execution. `artifacts/metadata.json` separately records the training and validation diagnostics for the currently shipped, prebuilt deployment bundle. Those values can differ because the bundle is a separately built artifact; do not treat the two records as one run or combine their metrics. Rebuild the bundle and regenerate its metadata whenever a new artifact is intended to replace the deployed one.

---

## Repository Files

| File | Role |
| :--- | :--- |
| [`restaurant_recommender.py`](restaurant_recommender.py) | Single source of truth: leakage-free preprocessing, `UserPreferences` validation, five ranking strategies, strict budget/location filters, partial-query training/evaluation, Protocol A/B, brand-disjoint and multi-seed evaluation, warmed latency, prior sensitivity, and versioned SHA-256 `save()`/`load()`. |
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
.\.venv\Scripts\Activate.ps1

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

# Full benchmark (Protocol A, country Protocol B w/ brand-clustered 95% CIs, partial-query profiles, brand split, seeds, latency, prior sweep) & save verified v2.2 bundle
python restaurant_recommender.py --epochs 20 --benchmark --save-dir artifacts
```

### Streamlit UI
The repository contains a checksum-verified schema-2.2 bundle in `artifacts/`. The CI workflow rebuilds and verifies this bundle before testing the Streamlit loader, and the post-merge schema-2.2 bundle was uploaded as a workflow artifact. For a fresh local build after changing model code or data, install the exact environment from `requirements-lock.txt`, rebuild, then launch:
```powershell
python scripts/build_artifacts.py --output artifacts --epochs 15 --seed 42
streamlit run streamlit_app.py
```
The UI offers cuisine and price-tier preferences, budget and country filters, city/country and service filters, five ranking strategies, ranked restaurant details, and explanations tied to the selected strategy's actual score components. Monetary budget queries require an explicit country; an optional source currency label is validated within that country. Cost log statistics, ECDF percentiles, and price-tier calibration are partitioned by country plus cleaned source currency label, so identical labels such as Dollar($) are never pooled across countries. Unknown original costs are excluded from budget-qualified results unless estimated prices are explicitly enabled. Estimated prices and unrated restaurants display as estimates and `Not rated`, respectively, instead of appearing free or as a zero rating. Prices are displayed in each restaurant's local currency and are not directly comparable. With no cuisine, location, or budget preference, the app describes its output as a broad catalog ranking rather than a personalized recommendation. The Simple cuisine TF-IDF strategy requires at least one cuisine preference; the app disables its search action and the API returns a validation error when none is supplied.

The Streamlit table uses reader-facing labels: `Ranking Score` maps to the API field `Match_Score`, and `Price Data Source` maps to `Cost_Source`. `Price for two` uses `Cost_Imputed` when `Cost_Was_Zero == 1`; the API retains the original price and source fields. Score explanations report weighted component contributions and an approximate total, rounded for display, then list query matches as catalog facts. For latent models, the latent similarity term is not presented as an exact cuisine or location contribution.

The UI also accepts optional `Like`, `Dislike`, or `Not interested` feedback for a restaurant in the current query. It stores only the generated query ID, restaurant ID, selected strategy, rank, feedback value, and UTC timestamp in SQLite. It does not collect a name, email, or account ID, and feedback does not affect rankings or model training. By default the database is `feedback.sqlite3` in the repository directory; set `RESTAURANT_RECOMMENDER_FEEDBACK_DB` to choose another path. Streamlit Community Cloud's local filesystem can reset on restart, so this prototype's local SQLite file is not durable hosted storage. Use a persistent database service before relying on feedback collection over time. These records are user-submitted signals, not verified satisfaction labels.

To rebuild the bundle after changing the model or dataset, run this once during preparation, then commit or deploy all six verified artifact files with `metadata.json`:
```powershell
python scripts/build_artifacts.py --output artifacts --epochs 15 --seed 42
```
For a bundle stored elsewhere, set `RESTAURANT_RECOMMENDER_ARTIFACT_DIR` to its directory before launching Streamlit. Load only bundles from trusted storage because the existing loader deserializes Python model files. The app reports an actionable error if the bundle is missing or its integrity check fails. Streamlit Community Cloud should use the repository, `main` branch, `streamlit_app.py` entry point, and the pinned root `requirements.txt`.

---

## REST API Schema (`demo_app.py`)

Start server locally on `127.0.0.1:8000` (deploy behind TLS + rate limiting if ever exposed publicly):
```powershell
python demo_app.py --artifacts artifacts --port 8000
```

| Endpoint | Method | Purpose & Contract |
| :--- | :--- | :--- |
| `/` | `GET` | Interactive web demo UI (builds result tables safely with `document.createElement` + `textContent`). |
| `/api/health` | `GET` | Returns `{"status": "ok", "restaurants": 9551, "keras_backend": "..."}`. |
| `/api/docs` | `GET` | Machine-readable request schema and error codes. |
| `/api/recommend` | `POST` | JSON object request (`Content-Type: application/json`, max 64 KB). Supports `cuisines`, `model`, `price_range`, `max_cost` (requires `country_code`), optional `budget_currency` (must match that country), strict bool `allow_estimated_cost` (default `false`), `city`, `country_code`, strict bool `strict_city`, `strict_country`, `strict_services`, `diverse_brands`, `relax_on_empty`, `top_k`, and `weights` (`sklearn` only). |
| `/api/similar` | `POST` | Item-to-item search (`restaurant_query` ID or name, `city`, `model`, `same_city`, `strict_unique`, `top_k`). Results include `Content_Similarity` (raw cosine), `Final_Ranking_Score` (the score used to rank), and legacy `Similarity` as an alias for raw cosine. |

### API Security & Error Codes
- `200 OK`: Returns `{"meta": {...}, "recommendations": [...]}`. Note `Cost_Was_Zero == 1` records are excluded from `max_cost` by default and labeled `Cost_Source: "Imputed Estimate"` when `allow_estimated_cost: true`.
- `400 Bad Request`: Malformed/non-object JSON, invalid field type/range, unsupported country code, invalid city/country combination, missing city/country for a strict location filter, `max_cost` without `country_code`, currency label not present in the selected country, or non-boolean flag (e.g., string `"false"`).
- `413 Payload Too Large`: Request body exceeds `65,536` bytes.
- `415 Unsupported Media Type`: Missing or non-`application/json` `Content-Type` header on `POST`.

### Example `curl` Request
```bash
curl -s -X POST http://127.0.0.1:8000/api/recommend \
  -H "Content-Type: application/json" \
  -d '{"cuisines":["Italian","Pizza"],"price_range":2,"max_cost":900,"budget_currency":"INR","country_code":1,"city":"New Delhi","strict_city":true,"strict_services":true,"online_delivery":true,"allow_estimated_cost":false,"model":"sklearn","top_k":5}'
```

---

## Trusted Model Persistence Notice
Saved model directories (`artifacts/`) follow **`ARTIFACT_SCHEMA_VERSION = "2.2"`** and record Python/library versions, partial-query training configuration, masked-price evaluation conditions, and SHA-256 checksums for all 6 bundle files in `metadata.json`. Checksums detect accidental corruption; they do not authenticate a manifest stored beside the files. Because `RestaurantRecommenderSystem.load()` deserializes `sklearn_pipeline.joblib` and `catalog.pkl`, **load artifacts only from trusted local storage**.

---

## Empirical Summary (Freshly Executed Notebook)

Local environment: Python 3.12.9, Windows 11, NumPy 2.5.5, scikit-learn 1.9.1, PyTorch 2.15.0+cpu, and Keras 3.15.1 on the PyTorch backend.

- **Protocol A:** Scikit-Learn scored 97.14% Cuisine Hit Rate@10 and 0.9733 Proxy NDCG@10 on the fixed persona set. Across seeds 42, 7, 123, its Proxy NDCG mean was 0.9746 with standard deviation 0.0016. These are preference-rule metrics, not user behavior outcomes.
- **Partial-query checks:** Across five fixed patterns, all engines matched the requested cuisine in the cuisine-only top 10. Criteria match rates for price-only were Scikit-Learn 100%, Keras 100%, PyTorch 10%; for mixed preferences they were Scikit-Learn 92.5%, Keras 97.5%, PyTorch 60%. These descriptive top-10 checks reveal model-specific constraint-alignment differences; they are not held-out user-preference evidence.
- **Protocol B:** The earlier fixed-first-cuisine benchmark values are **superseded** by the balanced cue-selection correction. Do not quote the previously displayed Protocol B rates or derived brand-split / multi-seed Protocol B values as results from the corrected method. Execute the committed notebook end-to-end to regenerate the cue distribution, model metrics, paired deltas, confidence intervals, and corresponding split/seed comparisons. Eligibility remains restricted to held-out rated, higher-rated, multi-cuisine anchors with sufficient same-country validation candidates; confidence intervals remain clustered by Canonical_Brand. These are catalog-retrieval proxies, not user satisfaction measurements.
- **Brand-disjoint cold start:** GroupShuffleSplit on Canonical_Brand previously produced 7,613 training rows, 1,938 validation rows, and zero overlapping brands. The Protocol B ranking metrics from that earlier run are superseded by the balanced cue-selection correction; rerun the notebook before quoting model-level item-split or brand-disjoint results. The split-overlap audit itself remains a separate cold-start check.
- **Seed stability:** Across seeds 42, 7, 123, Protocol A Proxy NDCG standard deviations were 0.0016 for Scikit-Learn, 0.0358 for PyTorch, and 0.0151 for Keras.
- **Auxiliary predictions:** Keras quality-head validation RMSE was 0.0830 (R² 0.5499, Spearman 0.6353). Price-head validation RMSE/MAE were 0.1795/0.1353 after the price feature block was zeroed at inference. These held-out catalog targets are separate from recommendation ranking and user preference accuracy.
- **Warmed latency (median / P95, ms):** popularity 5.906 / 7.180, PyTorch 9.751 / 15.357, Simple TF-IDF 11.478 / 13.153, Scikit-Learn 16.280 / 18.618, and Keras 16.702 / 25.030, measured in the final fresh local Python 3.12 Windows CPU run. Timing is machine- and load-dependent.
- **Automated verification:** PR #6 validation passed Ruff, dataset SHA-256 verification, pytest with the 80% coverage gate, and full notebook execution ([run #47348345963](https://github.com/subornoroychowdhury7-afk/task-2/actions/runs/47348345963)). PR #7 validation passed all 10 workflow steps, including evidence printing and executed-notebook artifact upload ([run #47351471629](https://github.com/subornoroychowdhury7-afk/task-2/actions/runs/47351471629)). The PR #7 post-merge `main` run #47 also completed successfully ([run #47353334957](https://github.com/subornoroychowdhury7-afk/task-2/actions/runs/47353334957)). PR #8 merged the country-aware currency correction and schema-2.2 deployment bundle. The post-merge `main` run [#47373559689](https://github.com/subornoroychowdhury7-afk/task-2/actions/runs/47373559689) passed: 41 tests, 88.91% coverage, dataset SHA-256 verification, schema-2.2 bundle build/upload, and notebook execution (8/8 cells, zero errors).
