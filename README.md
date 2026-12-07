# Task 2: Content-Based Restaurant Recommendation System

**Cognifyz Technologies — Machine Learning Internship Program**

A fit-safe, leakage-controlled **content-based restaurant recommendation ML prototype** matching diners by cuisine tags, ordinal price tier, budget, city/country filters, dining services (`Has Online delivery`, `Has Table booking`), and Bayesian credibility ratings. Statistical preprocessing and encoders are fitted on the training partition; a normal row split can still share heuristic restaurant-name groups across partitions, which is why a separate brand-disjoint evaluation is reported.

> **Scientific Scope Disclosure**: `Dataset .csv` contains restaurant catalog metadata and aggregate ratings—it has **no real user click, booking, or post-recommendation relevance logs**. Consequently:
> - `Cuisine_Hit_Rate@10` measures query preference self-consistency, and `Proxy_NDCG@10` evaluates ranking against an internal rule oracle (**Protocol A**).
> - **Protocol B** tests non-circular country-consistent masked-cuisine retrieval on unseen validation items (`val_idx`). For each sampled anchor, it selects one eligible cuisine cue using a deterministic, order-independent least-used-cuisine procedure with seeded tie-breaking and stable Restaurant ID ordering; cue counts are reported. Every model receives the same cue, anchor, and country-scoped candidate pool. Canonical_Brand cluster-bootstrap 95% confidence intervals are reported, with paired deltas against the `popularity`, `simple_tfidf`, and `sklearn` baselines. Its anchors are restricted to held-out rows with at least two cuisine tags, `Is_Rated == 1`, aggregate rating at least 3.5, and at least `max(2, min(k + 1, 5))` validation rows from the same country. It excludes single-cuisine, lower-rated, and unrated anchors, so it does not represent the complete catalog.
> - Keras quality regression is reported separately from ranking. Price-head RMSE/MAE is measured on held-out rows after zeroing the full price feature block; it describes masked-input price inference from non-price catalog attributes, not a user-preference or ranking metric.
> - `weights` in `UserPreferences` configures only the **Scikit-Learn** weighted multi-criteria engine; neural and baseline engines run distinct fixed ranking strategies (disclosed in `last_query_meta_`).
> - The existing 80/20 training/validation design is not a final untouched test set. Protocol B uses the validation partition and is a catalog-retrieval proxy, not an independent post-selection test or user-satisfaction result.
> - Country code 162 is mapped to the Philippines while its 22 source rows say `Botswana Pula(P)`; monetary budget queries for this code now fail closed until authoritative provenance resolves the conflict. Generic `Dollar($)` labels remain source-ambiguous even though learned cost partitions are country-scoped.
> - HMAC-SHA256 shared-secret message authentication code (MAC) verification is available when `RESTAURANT_ARTIFACT_SIGNING_KEY` is supplied out-of-band. It is optional for local development; serving environments can require it with `RESTAURANT_ARTIFACT_REQUIRE_SIGNATURE=1`. This is shared-key authentication, not an asymmetric public-key signature.
> - The feedback form writes to local SQLite by default or to PostgreSQL when `RESTAURANT_RECOMMENDER_DATABASE_URL` is configured. Feedback is currently audit-only and does not update rankings or train models.
> - A human-evaluation protocol and blank anonymized response template are provided, but no human study has been conducted and no participant data is included.


**Artifact-versus-notebook provenance:** The empirical summary below is emitted by the committed, end-to-end notebook execution. `artifacts/metadata.json` separately records the training and validation diagnostics for the currently shipped, prebuilt deployment bundle (intentionally tracked in `artifacts/` for zero-training Streamlit startup). Those values can differ because the bundle is a separately built artifact; do not treat the two records as one run or combine their metrics. Rebuild the bundle and regenerate its metadata whenever a new artifact is intended to replace the deployed one.

---

## Repository Files

| File | Role |
| :--- | :--- |
| [`restaurant_recommender.py`](restaurant_recommender.py) | Single source of truth: train-fit preprocessing, `UserPreferences` validation, five ranking strategies, strict budget/location filters, partial-query training/evaluation, Protocol A/B, brand-disjoint and multi-seed evaluation, warmed latency, prior sensitivity, and versioned artifact loading. |
| [`artifact_signing.py`](artifact_signing.py) / [`api_protection.py`](api_protection.py) | Optional HMAC manifest authentication and bearer-token / per-process rate-limit controls for the demo API. |
| [`feedback_store.py`](feedback_store.py) / [`requirements-postgres.txt`](requirements-postgres.txt) | Local SQLite fallback plus optional managed PostgreSQL feedback persistence. |
| [`demo_app.py`](demo_app.py) | Hardened HTTP REST API & single-page UI (DOM `textContent` XSS-safe rendering, 64 KB body limit `413`, strict JSON bool/dict checks `400`, `Content-Type` enforcement `415`, `/api/docs`, localhost default binding). |
| [`streamlit_app.py`](streamlit_app.py) | Additional interactive UI. Loads and checksum-verifies the trusted six-file bundle; it never trains models on app startup. |
| [`scripts/build_artifacts.py`](scripts/build_artifacts.py) | One-time artifact builder with immediate reload and integrity verification. |
| [`artifacts/`](artifacts/) | Versioned, checksummed bundle required by the Streamlit deployment (six model/catalog files plus metadata). |
| [`Task_2_Restaurant_Recommendation.ipynb`](Task_2_Restaurant_Recommendation.ipynb) | Jupyter & Google Colab report importing directly from `restaurant_recommender.py`; includes field-level data-quality/domain audits, per-model weakest-persona diagnostics, Protocol A/B, balanced-cue distributions, and reproducibility checks. Re-run all cells for current metrics. |
| [`DATA_AUDIT_REPORT.md`](DATA_AUDIT_REPORT.md) | Raw 9,551 × 21 field audit, numeric-domain checks, GPS sentinel counts, encoding artifacts, and documented currency-data limitations for the committed dataset checksum. |
| [`Task_2_Restaurant_Recommendation_Presentation.pptx`](Task_2_Restaurant_Recommendation_Presentation.pptx) | Source 11-slide deck. CI regenerates a synchronized version from the approved balanced-cue evidence snapshot and uploads it as the `task2-updated-presentation` workflow artifact. |
| [`scripts/refresh_presentation.py`](scripts/refresh_presentation.py) | Reproducible deck refresh for Protocol A/B metrics, brand-disjoint results, schema 2.2, and evaluation caveats. |
| [`scripts/prepare_human_evaluation.py`](scripts/prepare_human_evaluation.py) | Generates randomized A/B participant packets plus a separate facilitator-only strategy key from the trusted artifact bundle; never generates responses. |
| [`scripts/analyze_human_evaluation.py`](scripts/analyze_human_evaluation.py) | Validates consented blinded responses and calculates Precision@5, pooled-judgment Recall@5, NDCG@5, pairwise preferences, and participant-cluster bootstrap confidence intervals. |
| [`tests/`](tests/) | Automated tests for evaluation, API security, artifact signatures, fail-closed currency handling, feedback storage, recommendation behavior, and Streamlit preference combinations. |
| [`PRODUCTION_READINESS.md`](PRODUCTION_READINESS.md) | Implemented safeguards, production deployment prerequisites, and evaluation limitations that require real evidence. |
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
ruff check restaurant_recommender.py demo_app.py streamlit_app.py feedback_store.py api_protection.py artifact_signing.py scripts tests

# Full verification & coverage suite
pytest -v --cov=restaurant_recommender --cov=demo_app --cov=feedback_store --cov=api_protection --cov=artifact_signing --cov-report=term-missing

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

The UI also accepts optional `Like`, `Dislike`, or `Not interested` feedback for a restaurant in the current query. It stores only the generated query ID, restaurant ID, selected strategy, rank, feedback value, and UTC timestamp; it does not collect a name, email, or account ID. By default it uses local SQLite (`feedback.sqlite3`), which may be ephemeral on managed hosts. For durable hosted storage, install `requirements-postgres.txt` and configure `RESTAURANT_RECOMMENDER_DATABASE_URL` with a managed PostgreSQL connection string stored in the host's secret manager. Feedback remains audit-only: it does not affect rankings or model training, and is not a verified satisfaction label.

To rebuild the bundle after changing the model or dataset, run this once during preparation, then commit or deploy all six verified artifact files with `metadata.json`:
```powershell
python scripts/build_artifacts.py --output artifacts --epochs 15 --seed 42
```
For a bundle stored elsewhere, set `RESTAURANT_RECOMMENDER_ARTIFACT_DIR` to its directory before launching Streamlit. Load only bundles from trusted storage because the existing loader deserializes Python model files. The app reports an actionable error if the bundle is missing or its integrity check fails. Streamlit Community Cloud should use the repository, `main` branch, `streamlit_app.py` entry point, and the pinned root `requirements.txt`.

---

## Human Relevance Evaluation (real volunteer pilot)

The repository includes a blinded human-evaluation workflow, but **no human study has yet been conducted and no participant responses are included**. Offline Protocol A/B results remain catalog proxies, not user-satisfaction evidence.

### Prepare participant packets

Use a trusted schema-2.2 artifact bundle and keep the output directory private:

```bash
python scripts/prepare_human_evaluation.py \
  --artifacts artifacts \
  --output-dir private/human_evaluation_study \
  --participants 5 \
  --seed 42
```

The generator creates five realistic restaurant-search scenarios and five top-five A/B comparisons per participant. A balanced five-pair schedule is rotated across scenarios and participants. A/B orientation and scenario order are randomized. Each participant gets a CSV packet under `participants/`, with no model names or scores. The actual strategy mapping is written only to `study_key.csv`; never share that file with participants or commit it. The generator refuses to overwrite a non-empty output directory and aborts if any strategy cannot provide exactly five recommendations for a scenario.

Give each volunteer their matching packet and `PARTICIPANT_INSTRUCTIONS.md`. Obtain explicit informed consent before recording responses. Participants rate each restaurant from 1–5, choose A/B/tie once per comparison, give shared restaurants the same rating in both lists, and enter the study date. Do not collect names, contact details, or other identifying information.

### Analyze genuine responses

After five or more adult volunteers have completed the study, combine only the completed packets into a private response CSV and run:

```bash
python scripts/analyze_human_evaluation.py \
  private/consented_responses.csv \
  --study-key private/human_evaluation_study/study_key.csv \
  --output-dir reports/human_evaluation \
  --relevance-threshold 4 \
  --bootstrap-samples 2000 \
  --seed 42
```

The response CSV contains blind A/B labels only. The separate key unblinds strategies for analysis. The analyzer validates consent, key coverage, exactly five unique ranks per list, rating scale, one list preference per comparison, and consistent ratings for any restaurant shared across both lists. Incomplete A/B ratings are counted and excluded from ranking metrics; valid pairwise preferences remain reportable.

Outputs are aggregate-only: `summary.json`, `strategy_summary.csv`, `per_task_summary.csv`, `pairwise_summary.csv`, and `report.md`. No participant identifiers are written to these report tables.

### Metric interpretation

- **Precision@5:** fraction of the displayed five restaurants rated 4 or 5 by default.
- **Pooled-judgment Recall@5:** unique relevant restaurants in one list divided by unique relevant restaurants judged across the two lists shown for that participant/scenario. This is not full-catalog recall.
- **NDCG@5:** graded relevance using gain `2^(rating - 1) - 1` and rank discount.
- **Pairwise preference:** wins and ties by canonicalized strategy pair; randomized A/B votes are mapped back to model names before aggregation.
- **95% confidence intervals:** percentile bootstrap resampling participant-level means as clusters. They are descriptive uncertainty ranges, not hypothesis tests.

Five participants are a pilot minimum, not a representative sample. Report actual participant and comparison counts, date range, missing ratings, completeness, and limitations. Do not make population-level, causal, conversion, or customer-satisfaction claims from a small convenience sample. Keep response files and the unblinding key private; common private paths are excluded in `.gitignore`.

## REST API Schema (`demo_app.py`)

Start the demo locally on loopback:
```powershell
python demo_app.py --artifacts artifacts --host 127.0.0.1 --port 8000
```

For a non-loopback bind, configure a TLS-terminating reverse proxy first, then provide a random bearer token of at least 32 bytes and explicitly confirm the proxy setup:
```powershell
$env:RESTAURANT_API_TOKEN = "<store-a-random-secret-in-your-host-secret-manager>"
$env:RESTAURANT_API_TLS_TERMINATED = "1"
$env:RESTAURANT_API_RATE_LIMIT_PER_MINUTE = "120"
python demo_app.py --artifacts artifacts --host 0.0.0.0 --port 8000
```
The TLS flag is an operator assertion, not TLS provided by this Python server. The in-process rate limiter is single-process protection only; configure distributed, identity-aware rate limiting at the gateway. The interactive browser demo is disabled when bearer authentication is enabled; authenticated clients should call the JSON API.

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
- `401 Unauthorized`: Missing or invalid bearer token when `RESTAURANT_API_TOKEN` is configured.
- `413 Payload Too Large`: Request body exceeds `65,536` bytes.
- `415 Unsupported Media Type`: Missing or non-`application/json` `Content-Type` header on `POST`.
- `429 Too Many Requests`: Per-process sliding-window request limit exceeded.

### Example `curl` Request
```bash
curl -s -X POST http://127.0.0.1:8000/api/recommend \
  -H "Content-Type: application/json" \
  -d '{"cuisines":["Italian","Pizza"],"price_range":2,"max_cost":900,"budget_currency":"INR","country_code":1,"city":"New Delhi","strict_city":true,"strict_services":true,"online_delivery":true,"allow_estimated_cost":false,"model":"sklearn","top_k":5}'
```

---

## Trusted Model Persistence Notice
Saved model directories (`artifacts/`) follow **`ARTIFACT_SCHEMA_VERSION = "2.2"`** and record environment metadata plus SHA-256 checksums for all six model/catalog files. Checksums detect corruption but do not authenticate the publisher. The loader can verify an optional HMAC-SHA256 shared-secret MAC before joblib/pickle deserialization when `RESTAURANT_ARTIFACT_SIGNING_KEY` is configured. Generate a high-entropy secret with `python scripts/generate_artifact_signing_key.py`, store it in the artifact-builder secret store and serving secret store, and set `RESTAURANT_ARTIFACT_REQUIRE_SIGNATURE=1` at the serving environment once all deployed bundles are signed. Never commit the secret. Without the key, unsigned artifacts are accepted only when signature enforcement is not enabled. **Only load bundles from trusted storage.**

---

## Empirical Summary (Freshly Executed Notebook)

Local environment: Python 3.12.9, Windows 11, NumPy 2.5.5, scikit-learn 1.9.1, PyTorch 2.15.0+cpu, and Keras 3.15.1 on the PyTorch backend.

- **Protocol A:** Scikit-Learn scored 97.14% Cuisine Hit Rate@10 and 0.9733 Proxy NDCG@10 on the fixed persona set (Simple TF-IDF 97.14% / 0.9093, PyTorch 91.43% / 0.8788, Keras 67.14% / 0.8322, Popularity 11.43% / 0.4176). Across seeds 42, 7, 123, Scikit-Learn's Proxy NDCG mean was 0.9746 with standard deviation 0.0016. These are preference-rule metrics, not user behavior outcomes.
- **Partial-query checks:** Across five fixed patterns (top-10), criteria match rates for `cuisine_only` were Scikit-Learn 100%, PyTorch 100%, Keras 90%; for `price_only` they were Scikit-Learn 100%, Keras 100%, PyTorch 10%; and for `mixed` preferences they were Scikit-Learn 92.5%, Keras 92.5%, PyTorch 60.0%. These descriptive top-10 checks reveal model-specific constraint-alignment differences; they are not held-out user-preference evidence.
- **Protocol B (executed notebook on current codebase):** 60 sampled queries from 524 eligible validation anchors / 476 eligible `Canonical_Brand` groups (58 sampled brands, 39 unique cues); candidate pools are same-country validation rows excluding the anchor. In model order Keras, Scikit-Learn, Simple TF-IDF, PyTorch, Popularity: cue-match rates were 57.14%, 83.98%, 83.98%, 81.48%, 13.64%; withheld-cuisine recall was 60.97%, 39.86%, 35.14%, 44.03%, 68.61%; co-occurring twin rate was 18.24% ± 6.12 pp, 16.74% ± 6.73 pp, 16.40% ± 7.15 pp, 16.24% ± 6.38 pp, and 5.74% ± 2.45 pp (95% `Canonical_Brand` cluster-bootstrap half-widths). Mean catalog ratings were 3.509, 3.574, 2.947, 3.597, and 4.677 respectively. These remain restricted catalog-retrieval proxies, not user satisfaction or conversion measurements.
- **Brand-disjoint cold start (executed notebook on current codebase):** `GroupShuffleSplit` produced 7,667 training rows and 1,884 validation rows with zero `Canonical_Brand` overlap (vs. 353 overlapping name groups in the stratified item split). In the restricted 40-query masked-cuisine brand-holdout comparison, Scikit-Learn / Simple TF-IDF / PyTorch / Keras / Popularity cue-match rates were 85.50% / 85.50% / 83.50% / 60.75% / 13.50%; withheld-cuisine recall was 51.88% / 31.25% / 52.58% / 56.83% / 87.25%; co-occurring twin rate was 20.75% / 18.25% / 21.25% / 14.00% / 7.00%. Compare these metric-by-metric; different strategies optimize different objectives.
- **Seed stability:** Across seeds 42, 7, 123, Protocol A Proxy NDCG standard deviations were 0.0016 for Scikit-Learn, 0.0322 for PyTorch, and 0.0156 for Keras.
- **Auxiliary predictions:** Keras quality-head validation RMSE was 0.0835 (R² 0.5447, Spearman 0.6246). Price-head validation RMSE/MAE were 0.1788/0.1356 after the price feature block was zeroed at inference. These held-out catalog targets are separate from recommendation ranking and user preference accuracy.
- **Warmed latency (median / P95, ms):** popularity 6.368 / 9.069, PyTorch 11.305 / 13.325, Keras 13.573 / 15.610, Simple TF-IDF 14.148 / 17.807, and Scikit-Learn 22.662 / 37.341, measured on Python 3.12.9 Windows 11 CPU. Timing is machine- and load-dependent.
- **Automated verification:** Ruff lint passed; dataset SHA-256 matched `a6dd60a62021bf7e227a7998eb242b40e11b1919c0eb7d4039b1893c541bf33d`; schema-2.2 artifact bundle rebuilt and verified; 69/69 pytest tests passed with 89% combined coverage across `restaurant_recommender`, `demo_app`, `feedback_store`, `api_protection`, and `artifact_signing`; the full notebook executed all 8 code cells end-to-end with saved outputs and zero errors; and `Task_2_Restaurant_Recommendation_Presentation.pptx` was synchronized with the current outputs.
