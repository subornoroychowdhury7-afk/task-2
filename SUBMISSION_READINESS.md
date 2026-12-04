# Submission Readiness Notes — Task 2

**Project:** Cognifyz Technologies — Machine Learning Internship  
**Repository:** [task-2](https://github.com/subornoroychowdhury7-afk/task-2)  
**Live application:** [Streamlit demo](https://task002.streamlit.app/)

This document helps an evaluator distinguish verified engineering evidence from prototype limitations. It is intentionally conservative: metrics are not presented as proof of real-world user satisfaction.

## Verified repository evidence

- The project contains a 9,551-row restaurant catalog and a single-source recommender implementation in `restaurant_recommender.py`.
- Five distinct ranking strategies are exposed: popularity, cuisine TF-IDF, weighted Scikit-Learn, PyTorch latent retrieval, and Keras multi-task latent retrieval.
- Preprocessing, model evaluation, API behavior, feedback persistence, and Streamlit request paths have automated tests.
- The last verified main-branch CI run before the current evaluation-methodology PR passed Ruff, dataset SHA-256 verification, pytest with the 80% coverage gate, and full notebook execution. The current PR must pass its own CI before this correction is treated as verified.
- That test run reported 40 passing cases and 88.94% combined coverage.
- The notebook source includes field-level missing/blank/cardinality/numeric-domain/sentinel/encoding audits, per-model weakest-persona diagnostics, balanced-cue held-out retrieval with Canonical_Brand-clustered confidence intervals, brand-disjoint evaluation, multi-seed stability, and warmed inference latency. Re-execute it to refresh the displayed metrics.

See the [last successful main-branch CI run before this correction](https://github.com/subornoroychowdhury7-afk/task-2/actions/runs/47335779014). Check the current PR's Actions run for validation of the new changes.

## How to interpret the evaluation

The supplied dataset contains restaurant metadata and aggregate ratings, not user click-through, booking, conversion, or post-recommendation satisfaction labels.

Accordingly:

1. Protocol A measures consistency with a predefined preference-rule oracle. It is useful for regression testing and checking whether ranking logic follows its configured rules; it is not user-behavior relevance.
2. Protocol B measures a restricted, country-scoped catalog retrieval task on held-out validation items. One cuisine cue is selected per anchor with a deterministic, order-independent least-used-cuisine procedure and seeded tie-breaking; cue counts are reported. All models receive the same cue, anchor, and country-scoped candidate pool. Its eligibility rules exclude some catalog segments, and its results should not be generalized to every restaurant or every user.
3. Quality- and price-head RMSE/MAE are auxiliary predictions of catalog attributes. They are not recommendation ranking metrics.
4. Brand-disjoint evaluation is a cold-start robustness check under the documented heuristic brand grouping. The dataset does not provide an authoritative parent-brand identifier.
5. Latency figures are environment-specific measurements, not a production service-level guarantee.

A valid claim is that the system has been evaluated against explicit offline catalog proxies and regression checks. A claim that it has proven real-world user satisfaction would require a separate user study or interaction dataset. The repository now includes a consent-aware, anonymized evaluation protocol and blank response template; no participants have been evaluated and no human results are claimed.

## Known prototype boundaries

- **Feedback:** Like/Dislike/Not interested events are stored for audit, but do not currently update ranking weights or train the recommenders. The local SQLite file may be ephemeral on Streamlit Community Cloud.
- **Data repair:** Restaurant-name encoding repairs are explicit and auditable. They do not imply that every address, locality, cuisine, or currency text anomaly in the source dataset has been corrected.
- **Brand diversity:** Canonical brand grouping is heuristic because the source has no authoritative brand ID.
- **Artifacts:** The loader verifies checksums but deserializes trusted Python artifacts. Only load bundles from a trusted source.
- **Deployment:** CI verifies the code and notebook in GitHub Actions. It does not by itself prove that the public Streamlit deployment is currently healthy; verify the live app separately before submission.

## Recommended evaluator walkthrough

1. Open the live Streamlit app and run a cuisine-only query.
2. Add a city/country constraint and demonstrate that strict filters are respected.
3. Run a currency-scoped budget query, showing that unknown or imputed prices are not silently treated as observed costs.
4. Compare at least two ranking strategies and explain that their ranking objectives differ.
5. Open the notebook's evaluation section and explain the difference between Protocol A, Protocol B, auxiliary prediction metrics, and actual user satisfaction.
6. Show the passing CI workflow and the repository tests.
7. State the feedback and data limitations accurately rather than presenting them as solved production features.

## Reproducibility commands

```bash
ruff check restaurant_recommender.py demo_app.py streamlit_app.py feedback_store.py scripts tests
pytest -v --cov=restaurant_recommender --cov=demo_app --cov=feedback_store --cov-report=term-missing --cov-fail-under=80
```

For the full benchmark and notebook evidence, follow the commands and environment pins in [README.md](README.md). The committed notebook is the benchmark report source; the artifact metadata describes the separately built deployment bundle.
