# Task 2: Content-Based Restaurant Recommendation System

**Cognifyz Technologies — Machine Learning Internship Program**

An end-to-end, cleanly modular **content-based restaurant recommendation ML prototype** that matches diners by preferred cuisines, ordinal price tier, currency-scoped budget, city/country location, dining services (`Has Online delivery`, `Has Table booking`), and Bayesian credibility-weighted ratings.

> **Important Scope Disclosure**: `Dataset .csv` contains static restaurant metadata and historical aggregate ratings—it has **no user click, order, or post-recommendation relevance logs**. Consequently, all offline benchmarks report query-preference self-consistency (`Cuisine_Hit_Rate@10`), an internally defined rule proxy (`Proxy_NDCG@10`), and non-circular held-out masked-cuisine validation retrieval (`Protocol B`) rather than live production conversion accuracy.

---

## Repository Deliverables & Structure

| File | Description |
| :--- | :--- |
| [`restaurant_recommender.py`](restaurant_recommender.py) | **Single source of truth**: two-stage leakage-free preprocessing, `UserPreferences` validation, `ContentFeatureSpace`, 5 benchmarked engines, strict filtering, `save()`/`load()` persistence, dual evaluation protocols, warmed latency, Bayesian prior sensitivity, and CLI. |
| [`Task_2_Restaurant_Recommendation.ipynb`](Task_2_Restaurant_Recommendation.ipynb) | Executed **Jupyter Notebook & Google Colab** workbook that imports directly from `restaurant_recommender.py` (zero code duplication) for EDA, convergence plots, strictness demos, and benchmark charts. |
| [`demo_app.py`](demo_app.py) | Zero-dependency interactive HTML UI and JSON REST API (`/api/health`, `/api/recommend`, `/api/similar`) supporting pre-saved artifact bundles. |
| [`Task_2_Restaurant_Recommendation_Presentation.pptx`](Task_2_Restaurant_Recommendation_Presentation.pptx) | 11-slide non-technical & technical executive deck with updated metrics, GPS anomaly clarifications, and honest evaluation disclosures. |
| [`tests/test_recommender.py`](tests/test_recommender.py) | Automated `pytest` verification suite (16 tests) covering SHA-256 verification, zero-leakage isolation, currency budgets, strict empty filters, brand heuristics, serialization, and API validation. |
| [`.github/workflows/ci.yml`](.github/workflows/ci.yml) | Automated GitHub Actions CI running checksum checks, pytest suite, and notebook integrity checks on Python 3.12. |
| [`requirements.txt`](requirements.txt) / [`requirements-dev.txt`](requirements-dev.txt) | Clean split between core runtime inference/training dependencies and development/notebook/testing tools. |
| [`Dataset .csv`](Dataset%20.csv) | Included benchmark catalog (9,551 records) verified via SHA-256 for zero-friction reproducible execution. |

---

## Dataset Provenance & Integrity (`Dataset .csv`)

- **Source & Attribution**: Provided for **Cognifyz Technologies ML Internship Task 2** (public Zomato Restaurants educational snapshot). Distributed here for reproducible coursework/evaluation; verify commercial licensing with the original provider before commercial redistribution.
- **Checksum Verification (`SHA-256`)**: `a6dd60a62021bf7e227a7998eb242b40e11b1919c0eb7d4039b1893c541bf33d` (verified automatically in code and CI).
- **Catalog Scale**: `9,551` unique restaurants (`0` exact duplicate rows, `0` duplicate `Restaurant ID`s, `2,105` repeated restaurant name rows across multi-outlet chains), `15` countries, `141` cities, `12` currencies, and `146` distinct cuisine tags.

---

## Key Engineering & ML Design Highlights

### 1. Zero-Leakage Two-Stage Preprocessing (`clean_restaurants_deterministic` -> Split -> `StatisticalPreprocessor`)
- **Stage 1 (Deterministic Row Cleaning)**: UTF-8 replacement character repairs (*Brasília*, *São Paulo*, *İstanbul*, *Döner*, *Börek*, *Pounds(£)*), `Cuisines_Missing` flag (`9` US rows preserved as `"Unspecified"`), `Is_Rated` flag (`2,148` unrated `0.0★` rows with $\le 3$ votes), `Cost_Was_Zero` (`18` rows), zero-variance column removal (`Switch to order menu`), and explicit GPS anomaly separation:
  - **`497`** rows with **both** `Latitude == 0` AND `Longitude == 0` (`Coords_Both_Zero == 1`).
  - **`2`** rows with a **single zero** coordinate (`Coords_Partial_Zero == 1`: *InnerChef* `(28.0, 0.0)` and *Winona Forever* `(0.0, 174.779441)`).
  - **`499`** rows total with at least one zero coordinate (`Coords_Is_Imputed == 1` when filled from training city centroids strictly for macro city-level coordinates—**never** represented as real restaurant street GPS).
- **Stratified Split Before Statistics**: `train_test_split` (`80/20`, `7,640` train / `1,911` validation) runs *before* `StatisticalPreprocessor.fit(df_train)` learns cost medians, valid city centroids, frozen within-currency ECDF percentiles (`Cost_Percentile`), training rated mean $C \approx 3.44$, median votes $m = 59$, and quality bounds.
- **Rating Transparency**: `Aggregate rating` retains raw diner ratings (`0.0` where unrated), `Effective_Rating` applies neutral prior imputation *only* for unrated shrinkage, `Bayesian_Rating` applies $\frac{v}{v+m}R + \frac{m}{v+m}C$, and `Quality_Score` combines scaled Bayesian rating and log-votes (`Spearman rho >= 0.984` across $m \in [10..250]$).

### 2. Criteria, Validation, Strict Constraints & Brand Heuristics
- **Calibrated Price Matching**: Scikit-Learn scoring blends **Price Tier proximity (`65%`) + training-calibrated `Cost_Percentile` (`35%`)**, and neural query encoding uses matching empirical tier percentiles.
- **Currency-Scoped Budgets**: Supplying `max_cost` **requires** `budget_currency` (e.g., `"INR"`, `"GBP"`, `"USD"`) or `country_code`, raising a `ValueError` otherwise so Rupees are never compared directly against Pounds or Dollars.
- **Full Training City Coverage**: Encodes all training cities distinctly (`>125` cities, removing the prior 40-city limit), falling back to `"Other_City"` + country code only for unseen cities.
- **No Silent Fallback on Strict Filters**: Empty filter intersections return `0` rows with explicit `last_query_meta_["blocking_filters"]` diagnostics unless `relax_on_empty=True` is explicitly requested (and even then, `strict_city` and currency limits are never silently dropped).
- **Canonical Brand Heuristic & Ambiguous Lookups**: Normalizes possessives/outlet suffixes (e.g., *Giani* / *Giani's*, *Pizza Hut Delivery*, *'- Branch'*), and `lookup_restaurants()` + `Restaurant ID` selection resolves repeated chain names in item-to-item search.

### 3. Five Benchmarked Models & Reproducibility Note
1. **Popularity Baseline** & **Simple Cuisine TF-IDF Baseline**
2. **Scikit-Learn Weighted Multi-Criteria Cosine Engine**
3. **PyTorch Denoising Representation Autoencoder** (32-D normalized latent space)
4. **Keras Multi-Task Content, Quality & Price Network** (integrates `recon_head`, `quality_head`, and `price_head` in `_keras_scores()`)

> **Keras Backend Note**: Locally, Keras uses the **PyTorch backend** (`KERAS_BACKEND=torch`) unless TensorFlow is installed; on Google Colab, Keras automatically uses **TensorFlow**. Exact numerical weights and convergence curves can differ slightly between backends due to floating-point backend differences.

---

## Fresh-Clone Setup & Execution

### 1. Create & Activate Environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Minimal runtime (recommender module + web demo)
pip install -r requirements.txt

# Or full development environment (adds pytest, notebooks, plots, slides)
pip install -r requirements-dev.txt
```

### 2. Verify Checksum, Run Tests, CLI, Web Demo & Notebook
```powershell
# Run full 16-test verification suite
pytest -v

# Run full benchmark (Protocol A, Protocol B held-out, warmed P50/P95 latency, prior sensitivity) + save artifacts
python restaurant_recommender.py --epochs 20 --benchmark --save-dir artifacts

# Launch interactive Web Demo UI & JSON REST API (http://127.0.0.1:8000)
python demo_app.py --artifacts artifacts --port 8000

# Launch Jupyter Notebook
jupyter notebook Task_2_Restaurant_Recommendation.ipynb
```

### 3. Google Colab Usage
1. Upload [`Task_2_Restaurant_Recommendation.ipynb`](Task_2_Restaurant_Recommendation.ipynb), [`restaurant_recommender.py`](restaurant_recommender.py), and [`Dataset .csv`](Dataset%20.csv) to Google Colab `/content/` (Cell 1 prompts if missing).
2. Click **Runtime -> Run all**. Colab automatically uses the TensorFlow Keras backend.
