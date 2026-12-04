# Submission Readiness Notes — Task 2

**Project:** Cognifyz Technologies — Machine Learning Internship  
**Repository:** [task-2](https://github.com/subornoroychowdhury7-afk/task-2)  
**Live application:** [Streamlit demo](https://task002.streamlit.app/)

This document helps an evaluator distinguish verified engineering evidence from prototype limitations. It is intentionally conservative: metrics are not presented as proof of real-world user satisfaction.

## Verified repository evidence

- The project contains a 9,551-row restaurant catalog and a single-source recommender implementation in `restaurant_recommender.py`.
- Five distinct ranking strategies are exposed: popularity, cuisine TF-IDF, weighted Scikit-Learn, PyTorch latent retrieval, and Keras multi-task latent retrieval.
- Preprocessing, model evaluation, API behavior, feedback persistence, and Streamlit request paths have automated tests.
- PR #6 (balanced Protocol B cues, regression tests, notebook audit instrumentation, and human-evaluation protocol) is merged into `main` as commit `6f112f25b3cc53705ce72bc4d97690f164d6e41f`.
- PR #7 (raw dataset audit, reproducible CI output capture, and executed-notebook evidence artifact) is merged into `main` as commit `6b3b7f5b2be6fed2b89a6f9be87d782740e6dec1`.
- PR #6 CI passed Ruff, dataset SHA-256 verification, pytest with the 80% coverage gate, and full notebook execution. PR #7 validation passed all 10 workflow steps, including audit/evaluation output capture and executed-notebook artifact upload ([run #47351471629](https://github.com/subornoroychowdhury7-afk/task-2/actions/runs/47351471629)). PR #7 post-merge `main` run #47 completed successfully ([run #47353334957](https://github.com/subornoroychowdhury7-afk/task-2/actions/runs/47353334957)).
- The committed notebook source includes field-level missing/blank/cardinality/numeric-domain/sentinel/encoding audits, per-model weakest-persona diagnostics, balanced-cue held-out retrieval with Canonical_Brand-clustered confidence intervals, brand-disjoint evaluation, multi-seed stability, and warmed inference latency. Re-execute it to refresh displayed metrics.
- [DATA_AUDIT_REPORT.md](DATA_AUDIT_REPORT.md) records a raw-source audit of the committed 9,551 × 21 dataset: no null cells or duplicate restaurant IDs, 9 blank cuisine cells, zero violations in the tested numeric/service rules, 497 both-zero GPS records, 2 partial-zero GPS records, and documented encoding/currency caveats.

See the [successful PR #6 validation run](https://github.com/subornoroychowdhury7-afk/task-2/actions/runs/47348345963) and the [post-merge main run](https://github.com/subornoroychowdhury7-afk/task-2/actions/runs/47349897664).

## How to interpret the evaluation

The supplied dataset contains restaurant metadata and aggregate ratings, not user click-through, booking, conversion, or post-recommendation satisfaction labels.

Accordingly:

1. Protocol A measures consistency with a predefined preference-rule oracle. It is useful for regression testing and checking whether ranking logic follows its configured rules; it is not user-behavior relevance.
2. Protocol B measures a restricted, country-scoped catalog retrieval task on held-out validation items. Interpret results metric-by-metric: popularity can lead on mean catalog rating and withheld-cuisine recall while personalized models lead on explicit cue alignment. This is an objective trade-off, not evidence that every neural model is superior; do not collapse the table into a single winner. One cuisine cue is selected per anchor with a deterministic, order-independent least-used-cuisine procedure and seeded tie-breaking; cue counts are reported. All models receive the same cue, anchor, and country-scoped candidate pool. Its eligibility rules exclude some catalog segments, and its results should not be generalized to every restaurant or every user.
3. Quality- and price-head RMSE/MAE are auxiliary predictions of catalog attributes. They are not recommendation ranking metrics.
4. Brand-disjoint evaluation is a cold-start robustness check under the documented heuristic brand grouping. The dataset does not provide an authoritative parent-brand identifier.
5. Latency figures are environment-specific measurements, not a production service-level guarantee.

A valid claim is that the system has been evaluated against explicit offline catalog proxies and regression checks. A claim that it has proven real-world user satisfaction would require a separate user study or interaction dataset. The repository now includes a consent-aware, anonymized evaluation protocol and blank response template; no participants have been evaluated and no human results are claimed.

## Known prototype boundaries

- **Feedback:** Like/Dislike/Not interested events are stored for audit, but do not currently update ranking weights or train the recommenders. The local SQLite file may be ephemeral on Streamlit Community Cloud.
- **Data repair:** Restaurant-name encoding repairs are explicit and auditable. They do not imply that every address, locality, cuisine, or currency text anomaly in the source dataset has been corrected. The field audit found 103 restaurant-name rows with replacement characters, 80 currency rows with replacement characters, and other affected text fields.
- **Currency semantics:** The raw `Dollar($)` label remains shared across Australia, Canada, Singapore, and the United States; the Philippines country group remains labelled `Botswana Pula(P)`. The currency correction on this branch partitions learned log-cost statistics, frozen ECDFs, and currency-tier percentiles by `Country Code + Currency_Clean`. Monetary budget requests require `country_code`; an optional `budget_currency` must exist in that country. No source labels or exchange rates are fabricated. The prebuilt deployment bundle must be rebuilt under artifact schema 2.2 before deployment. See [DATA_AUDIT_REPORT.md](DATA_AUDIT_REPORT.md).
- **Brand diversity:** Canonical brand grouping is heuristic because the source has no authoritative brand ID.
- **Artifacts:** The loader verifies checksums but deserializes trusted Python artifacts. Only load bundles from a trusted source.
- **Deployment:** CI verifies the code and notebook in GitHub Actions. It does not by itself prove that the public Streamlit deployment is currently healthy; verify the live app separately before submission. The artifact schema change to 2.2 requires rebuilding and deploying the complete six-file bundle before the current hosted app can load the updated code.

## Recommended evaluator walkthrough

1. Open the live Streamlit app and run a cuisine-only query.
2. Add a city/country constraint and demonstrate that strict filters are respected.
3. Run a budget query with an explicit `country_code` and matching optional `budget_currency`, showing that unknown or imputed prices are not silently treated as observed costs. The application rejects a currency label that does not occur in the selected country.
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
