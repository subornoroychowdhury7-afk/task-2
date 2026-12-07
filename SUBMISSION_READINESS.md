# Submission Readiness Notes — Task 2

**Project:** Cognifyz Technologies — Machine Learning Internship  
**Repository:** [task-2](https://github.com/subornoroychowdhury7-afk/task-2)  
**Live application:** [Streamlit demo](https://task002.streamlit.app/)

This document separates verified engineering evidence from prototype limitations. It does not present offline proxy metrics as proof of real-world user satisfaction.

## Verified repository and CI evidence

- The project contains a 9,551-row restaurant catalog and a single-source recommender implementation in `restaurant_recommender.py`.
- Five distinct ranking strategies are exposed: popularity, cuisine TF-IDF, weighted Scikit-Learn, PyTorch latent retrieval, and Keras multi-task latent retrieval.
- Preprocessing, model evaluation, API behavior, feedback persistence, and Streamlit request paths have automated tests.
- PR #6 (balanced Protocol B cue selection, regression tests, notebook audit instrumentation, and human-evaluation protocol) and PR #7 (raw dataset audit and reproducible CI evidence capture) are merged into `main`.
- PR #8 (country-aware currency statistics and budget filters, country-scoped API/UI contracts, schema-2.2 artifacts, and regression tests) is merged into `main` as commit `9607766285649129913e74ae92f20dc5b66809f7`.
- Post-merge CI run [#47373559689](https://github.com/subornoroychowdhury7-afk/task-2/actions/runs/47373559689) passed on the current `main` head. It verified Ruff, the dataset SHA-256, schema-2.2 artifact construction and upload, the test suite, coverage, and full notebook execution.
- Latest local verification on current `main` updates: 69/69 tests passed; combined coverage was 89% across `restaurant_recommender`, `demo_app`, `feedback_store`, `api_protection`, and `artifact_signing` (against the 80% CI gate); Ruff passed; the schema-2.2 artifact bundle rebuilt cleanly; the notebook executed 8/8 code cells with all outputs preserved; and `Task_2_Restaurant_Recommendation_Presentation.pptx` was refreshed in-repo. Post-merge GitHub Actions CI is also verified upon push.
- The committed notebook includes field-level data-quality/domain audits, per-model diagnostics, balanced-cue held-out retrieval, brand-disjoint evaluation, multi-seed stability, and warmed inference latency. Re-execute it to refresh empirical outputs.

## Live application smoke test

The live Streamlit app was opened successfully by the project owner. A country-scoped India budget query returned ten listed restaurants; all displayed the source currency label `Indian Rupees(Rs.)` and observed average costs for two at or below ₹1,000. This is a user-reported manual smoke test, not an independently captured deployment log or a comprehensive UI test. The returned results spanned multiple Indian cities, which is expected when India is selected without a city restriction.

## How to interpret the evaluation

The supplied dataset contains restaurant metadata and aggregate ratings, not user click-through, booking, conversion, or post-recommendation satisfaction labels.

1. Protocol A measures consistency with a predefined preference-rule oracle. It is useful for regression testing; it is not user-behavior relevance.
2. Protocol B measures a restricted, country-scoped catalog retrieval task on held-out validation items. Interpret results metric-by-metric; different strategies optimize different objectives. One cuisine cue is selected per anchor using a deterministic, order-independent least-used-cuisine procedure with seeded tie-breaking. All models receive the same cue, anchor, and country-scoped candidate pool. Eligibility rules exclude some catalog segments, so results should not be generalized to every restaurant or user.
3. Quality- and price-head RMSE/MAE are auxiliary predictions of catalog attributes, not recommendation ranking metrics.
4. Brand-disjoint evaluation is a cold-start robustness check under heuristic brand grouping. The dataset has no authoritative parent-brand identifier.
5. Latency figures are environment-specific measurements, not a production service-level guarantee.

A valid claim is that the system has been evaluated against explicit offline catalog proxies and regression checks. A claim that it has proven real-world user satisfaction would require a separate user study or interaction dataset.

## Known prototype boundaries

- **Human evaluation:** A consent-aware protocol and blank anonymized response template are provided. No participant study has been conducted and no human-evaluation results are claimed.
- **Feedback:** Like/Dislike/Not interested events are stored for audit, but do not currently update ranking weights or train the recommenders. Streamlit Community Cloud's local filesystem may reset, so SQLite feedback is not durable hosted storage.
- **Data repair:** Restaurant-name encoding repairs are explicit and auditable. They do not imply that every address, locality, cuisine, or currency text anomaly has been corrected.
- **Currency semantics:** Learned log-cost statistics, frozen ECDF distributions, and price-tier calibration are partitioned by `Country Code + Currency_Clean`. Monetary budget requests require an explicit country; an optional currency label must occur in that country. The source's generic `Dollar($)` label remains semantically ambiguous across Australia, Canada, Singapore, and the United States. Country code 162 is mapped to the Philippines in the project map but its source rows say `Botswana Pula(P)`; this source anomaly is preserved rather than guessed or rewritten. No exchange rates are fabricated.
- **Artifacts:** The repository contains a checksum-verified schema-2.2 deployment bundle. CI rebuilds and verifies the bundle. The loader verifies checksums but deserializes trusted Python artifacts; load only bundles from a trusted source.
- **Deployment:** CI verifies code, artifacts, and notebook execution, but CI alone does not prove hosted availability. The project owner has manually confirmed the live app loads and has completed the budget smoke test described above.

## Recommended evaluator walkthrough

1. Open the [live Streamlit app](https://task002.streamlit.app/) and run a cuisine-only query.
2. Add a city/country constraint and demonstrate that strict filters are respected.
3. Run a budget query with an explicit country and matching optional currency label. Show that only observed costs within budget are returned by default.
4. Compare at least two ranking strategies and explain that their ranking objectives differ.
5. Open the notebook's evaluation section and distinguish Protocol A, Protocol B, auxiliary prediction metrics, and actual user satisfaction.
6. Show the passing [post-merge CI run #47373559689](https://github.com/subornoroychowdhury7-afk/task-2/actions/runs/47373559689), repository tests, and schema-2.2 workflow artifacts.
7. State the feedback, currency-source, and human-evaluation limitations accurately.

## Reproducibility commands

```bash
ruff check restaurant_recommender.py demo_app.py streamlit_app.py feedback_store.py api_protection.py artifact_signing.py scripts tests
pytest -v --cov=restaurant_recommender --cov=demo_app --cov=feedback_store --cov=api_protection --cov=artifact_signing --cov-report=term-missing --cov-fail-under=80
```

For the full benchmark and notebook evidence, follow the commands and environment pins in [README.md](README.md). The committed notebook is the benchmark report source; artifact metadata describes the separately built deployment bundle.
