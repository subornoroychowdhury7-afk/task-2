# Task 2: Content-Based Restaurant Recommendation System

**Cognifyz Technologies — Machine Learning Internship Program**

An audited, leakage-free **content-based restaurant recommendation ML prototype** matching diners by cuisine tags, ordinal price tier, strict currency-scoped budget, city/country filters, dining services (`Has Online delivery`, `Has Table booking`), and Bayesian credibility ratings.

> **Scientific Scope Disclosure**: `Dataset .csv` contains restaurant catalog metadata and aggregate ratings—it has **no real user click, booking, or post-recommendation relevance logs**. Consequently:
> - `Cuisine_Hit_Rate@10` measures query preference self-consistency, and `Proxy_NDCG@10` evaluates ranking against an internal rule oracle (**Protocol A**).
> - **Protocol B** tests non-circular country-consistent masked-cuisine retrieval on unseen validation items (`val_idx`) with 95% confidence intervals, compared against both `popularity` (Bayesian quality/popularity baseline) and `simple_tfidf` baselines.
> - Keras auxiliary regression (`RMSE`, $R^2$, Spearman $\rho$) measures catalog target prediction separately from ranking quality.
> - `weights` in `UserPreferences` configures only the **Scikit-Learn** weighted multi-criteria engine; neural and baseline engines run distinct fixed ranking strategies (disclosed in `last_query_meta_`).

---

## Repository Files

| File | Role |
| :--- | :--- |
| [`restaurant_recommender.py`](restaurant_recommender.py) | Single source of truth: Stage-1 deterministic cleaning, Stage-2 train-fit statistics (`StatisticalPreprocessor`), `UserPreferences` strict validation, `ContentFeatureSpace`, 5 ranking strategies, strict budget/location filters, Protocol A/B, `compare_item_vs_brand_disjoint`, `evaluate_seed_stability`, warmed P50/P95 latency, prior sensitivity, and versioned SHA-256 `save()`/`load()`. |
| [`demo_app.py`](demo_app.py) | Hardened HTTP REST API & single-page UI (DOM `textContent` XSS-safe rendering, 64 KB body limit `413`, strict JSON bool/dict checks `400`, `Content-Type` enforcement `415`, `/api/docs`, localhost default binding). |
| [`Task_2_Restaurant_Recommendation.ipynb`](Task_2_Restaurant_Recommendation.ipynb) | Executed Jupyter & Google Colab notebook importing directly from `restaurant_recommender.py` with zero code duplication. |
| [`Task_2_Restaurant_Recommendation_Presentation.pptx`](Task_2_Restaurant_Recommendation_Presentation.pptx) | 11-slide technical & executive presentation generated directly from live benchmark runs. |
| [`tests/test_recommender.py`](tests/test_recommender.py) | 20 automated `pytest` tests + coverage gate (`87%` measured locally). |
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
ruff check restaurant_recommender.py demo_app.py tests

# Full verification & coverage suite
pytest -v --cov=restaurant_recommender --cov=demo_app --cov-report=term-missing

# Full benchmark (Protocol A, country Protocol B w/ 95% CIs, brand-disjoint split, multi-seed, latency, prior sweep) & save verified v2.0 bundle
python restaurant_recommender.py --epochs 20 --benchmark --save-dir artifacts
```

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
| `/api/recommend` | `POST` | JSON object request (`Content-Type: application/json`, max 64 KB). Supports `cuisines`, `model`, `price_range`, `max_cost`, `budget_currency`, strict bool `allow_estimated_cost` (default `false`), `city`, `country_code`, strict bool `strict_city`, `strict_country`, `strict_services`, `diverse_brands`, `relax_on_empty`, `top_k`, and `weights` (`sklearn` only). |
| `/api/similar` | `POST` | Item-to-item search (`restaurant_query` ID or name, `city`, `model`, `same_city`, `strict_unique`, `top_k`). |

### API Security & Error Codes
- `200 OK`: Returns `{"meta": {...}, "recommendations": [...]}`. Note `Cost_Was_Zero == 1` records are excluded from `max_cost` by default and labeled `Cost_Source: "Imputed Estimate"` when `allow_estimated_cost: true`.
- `400 Bad Request`: Malformed JSON, non-object JSON payload (e.g., list/scalar), invalid field range, invalid `budget_currency`, `max_cost` without currency/country, or non-boolean flag (e.g., string `"false"`).
- `413 Payload Too Large`: Request body exceeds `65,536` bytes.
- `415 Unsupported Media Type`: Missing or non-`application/json` `Content-Type` header on `POST`.

### Example `curl` Request
```bash
curl -s -X POST http://127.0.0.1:8000/api/recommend \
  -H "Content-Type: application/json" \
  -d '{"cuisines":["Italian","Pizza"],"price_range":2,"max_cost":900,"budget_currency":"INR","city":"New Delhi","strict_city":true,"strict_services":true,"online_delivery":true,"allow_estimated_cost":false,"model":"sklearn","top_k":5}'
```

---

## Trusted Model Persistence Notice
Saved model directories (`artifacts/`) follow **`ARTIFACT_SCHEMA_VERSION = "2.0"`** and record Python/library versions plus SHA-256 checksums for all 6 bundle files in `metadata.json`. Because `RestaurantRecommenderSystem.load()` deserializes `sklearn_pipeline.joblib` and `catalog.pkl`, **load artifacts only from trusted local storage**—tampered or mismatched bundles fail SHA-256 verification before loading.

---

## Empirical Summary (Freshly Executed Notebook)

Local environment: Python 3.12.9, Windows 11, NumPy 2.5.5, scikit-learn 1.9.1, PyTorch 2.15.0+cpu, and Keras 3.15.1 on the PyTorch backend.

- **Protocol A:** Scikit-Learn scored 97.14% Cuisine Hit Rate@10 and 0.9733 Proxy NDCG@10 on the fixed persona set. Across seeds 42, 7, 123, its Proxy NDCG mean was 0.9746 with standard deviation 0.0016. These are preference-rule metrics, not user behavior outcomes.
- **Protocol B:** 60 held-out validation queries used the same country-scoped candidate pools for all five strategies (mean pool size 1,506.2). Co-occurring Twin Rate@10 (mean ± 95% CI half-width) was Keras 20.5% ± 7.3, PyTorch 12.2% ± 5.4, Scikit-Learn 9.2% ± 5.5, Simple TF-IDF 9.2% ± 5.5, and popularity 7.3% ± 2.9. Paired deltas versus Scikit-Learn were Keras +11.3 ± 8.4 and PyTorch +3.0 ± 2.3 percentage points for this metric. Popularity had the highest withheld-cuisine recall (61.1% ± 10.9); Keras scored 49.4% ± 11.4, PyTorch 35.8% ± 10.5, and Scikit-Learn 21.7% ± 9.3. The results show metric trade-offs rather than a universal neural-model win.
- **Brand-disjoint cold start:** GroupShuffleSplit on Canonical_Brand produced 7,613 training rows, 1,938 validation rows, and zero overlapping brands. On 40 queries, Scikit-Learn's co-occurring twin rate changed from 12.25% (item split) to 9.00% (brand-disjoint); each model's split results are reported separately in the notebook.
- **Seed stability:** Scikit-Learn's Protocol A Proxy NDCG standard deviation was 0.0016; PyTorch's was 0.0086 and Keras's was 0.0289 across seeds 42, 7, 123.
- **Auxiliary predictions:** Keras validation RMSE was 0.0816 for quality and 0.0791 for price. These regression metrics are separate from recommendation ranking.
- **Warmed latency (median / P95, ms):** popularity 2.304 / 3.101, PyTorch 4.905 / 6.549, Keras 7.736 / 9.491, Simple TF-IDF 7.807 / 8.922, and Scikit-Learn 12.696 / 14.290, measured on the local Windows CPU environment.
- **Observed test warning:** pytest reported 14,638 repeated upstream Keras/PyTorch and NumPy deprecation warnings about __array__ not accepting a copy keyword. The suite passed; the warning did not affect the observed metrics.
