# Project Plan & Execution Schedule — Task 2: Restaurant Recommendation System

**Project:** Cognifyz Technologies — Machine Learning Internship (Task 2)  
**Objective:** Build, scientifically evaluate, verify, and document an end-to-end **content-based restaurant recommendation prototype** using [`Dataset .csv`](Dataset%20.csv) (9,551 restaurants, 15 countries, 141 cities, 12 currencies).

---

## Structured Project Schedule & Timeline

| Phase | Milestone / Task | Key Deliverables | Planned Effort | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1: Environment & Data Audit** | Isolate Python 3.12 virtual environment (`.venv`), separate runtime vs. dev dependencies (`requirements.txt` / `requirements-dev.txt`), compute & pin dataset SHA-256 checksum, and separate exact missing/zero/GPS anomalies (`497` both-zero vs `2` partial-zero GPS). | `requirements*.txt`, Data Provenance & Audit | Day 1 (2 hrs) | Completed |
| **Phase 2: Two-Stage Zero-Leakage Preprocessing** | Implement Stage 1 deterministic cleaning (`clean_restaurants_deterministic`) followed by an 80/20 stratified train/val split before Stage 2 (`StatisticalPreprocessor.fit(df_train)` for medians, centroids, frozen ECDFs, and Bayesian priors). | Two-Stage Preprocessing in `restaurant_recommender.py` | Day 1–2 (3 hrs) | Completed |
| **Phase 3: Validated Criteria & Safeguards** | Add strict `UserPreferences` validation, currency-scoped `max_cost` filtering, full training city encoding, Tier + `Cost_Percentile` blending, zero silent empty-filter fallbacks, canonical brand heuristics, and ID/city item lookup. | Validated Query & Feature Space (`ContentFeatureSpace`) | Day 2 (3 hrs) | Completed |
| **Phase 4: Multi-Model Engines & Persistence** | Implement and benchmark Popularity, Simple TF-IDF, Scikit-Learn Multi-Criteria Cosine, PyTorch 32-D Denoising Autoencoder, and Keras Multi-Task Net (integrating `price_head` + `quality_head`), plus `save()`/`load()`. | 5 Engines + Artifact Serialization + `demo_app.py` | Day 3–4 (5 hrs) | Completed |
| **Phase 5: Dual Scientific Evaluation** | Execute Protocol A (persona alignment `Cuisine_Hit_Rate@10`, rule-based `Proxy_NDCG@10`), Protocol B (non-circular held-out masked-cuisine validation retrieval), warmed median/P95 latency benchmarks, and Bayesian prior stability sweep. | Dual Evaluation, Latency & Sensitivity Suite | Day 4 (3 hrs) | Completed |
| **Phase 6: Single-Source Notebook Refactor** | Refactor `Task_2_Restaurant_Recommendation.ipynb` to import directly from `restaurant_recommender.py`, removing duplicate logic, fixing leakage ordering, and executing cleanly end-to-end. | Refactored Executed Notebook (`.ipynb`) | Day 5 (3 hrs) | Completed |
| **Phase 7: CI, Expanded Tests & Executive Deck** | Expand `tests/test_recommender.py` (16 tests), add `.github/workflows/ci.yml`, update `Task_2_Restaurant_Recommendation_Presentation.pptx` with accurate claims/charts, and verify visually. | 16/16 Pytest, GitHub Actions CI, `.pptx` Deck, `README.md` | Day 5 (3 hrs) | Completed |
