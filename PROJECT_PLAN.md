# Project Plan & Execution Schedule — Task 2: Restaurant Recommendation System

**Project:** Cognifyz Technologies — Machine Learning Internship (Task 2)  
**Objective:** Build, scientifically evaluate, harden, and document an end-to-end **content-based restaurant recommendation ML prototype** using [`Dataset .csv`](Dataset%20.csv) (9,551 restaurants, 15 countries, 141 cities, 12 currencies).

---

## Structured Project Schedule & Timeline

| Phase | Milestone / Task | Verified Deliverables | Planned Effort | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1: Environment & Data Audit** | Isolate Python 3.12 virtual environment (`.venv`), split dependencies (`requirements.txt`, `requirements-dev.txt`, pinned `requirements-lock.txt`), verify CSV SHA-256 checksum, and distinguish GPS anomalies (`497` both-zero vs `2` partial-zero). | `requirements*.txt`, SHA-256 Provenance & Audit | Day 1 (2 hrs) | Completed |
| **Phase 2: Zero-Leakage Preprocessing** | Implement Stage 1 deterministic row cleaning prior to stratified item AND brand-disjoint (`GroupShuffleSplit`) splits, then Stage 2 `StatisticalPreprocessor` (frozen ECDFs, train-only centroids & Bayesian priors). | Two-Stage Pipeline in `restaurant_recommender.py` | Day 1–2 (3 hrs) | Completed |
| **Phase 3: Criteria, Budgets & Safety** | Validate `UserPreferences`, enforce observed-cost default for `max_cost` (`allow_estimated_cost=False`), support currency scoping & full training city encoding, document custom weights scope (`sklearn` only), and block silent filter overrides. | Validated Feature & Strict Filter Engine | Day 2 (3 hrs) | Completed |
| **Phase 4: 5 Strategies & Versioned Bundles** | Implement Bayesian Quality/Popularity baseline, Simple TF-IDF baseline, Scikit-Learn weighted multi-criteria cosine, PyTorch 32-D Autoencoder, and Keras Multi-Task Net; train neural engines on randomized partial preference blocks and use schema v2.2 + SHA-256 `save()`/`load()` with optional HMAC signing. | 5 Strategies & Integrity-Checked Persistence | Day 3–4 (5 hrs) | Completed |
| **Phase 5: Multi-Protocol Evaluation** | Execute Protocol A, partial-query neural comparisons, country-consistent Protocol B (brand-clustered 95% CIs, explicit anchor criteria, sample/finite checks), brand-disjoint cold-start evaluation, multi-seed stability (`42, 7, 123`), warmed median/P95 latency, and Bayesian prior sensitivity. | Audited Dual Evaluation & Stability Suite | Day 4 (3 hrs) | Completed |
| **Phase 6: Single-Source Notebook & Web Security** | Maintain single-source `Task_2_Restaurant_Recommendation.ipynb`, harden `demo_app.py` (XSS-safe DOM `textContent`, 64 KB limit `413`, strict bools & JSON dict `400`, `Content-Type` `415`, `/api/docs`), and add a Streamlit UI that loads a verified prebuilt bundle. | Executed `.ipynb`, hardened API, Streamlit UI and six-file bundle | Day 5 (3 hrs) | Completed |
| **Phase 7: CI Gates, Presentation & Docs** | Run Ruff lint, pytest coverage (`>=80%`), full notebook execution in `.github/workflows/ci.yml`, regenerate `.pptx` from actual benchmark outputs, and finalize `README.md`. | 69 pytest cases passed (89% combined coverage on the latest verified run), CI gate, synced `.pptx` & `.ipynb` | Day 5 (3 hrs) | Completed |
