# Independent Holdout Evaluation — Runbook

## Why this exists

The current 80/20 split is the model-development train/validation split. It is not an untouched final test set. This runbook creates a separate 20% brand-group holdout before the next evaluation release.

## Create the private split once

From the repository root, in an environment with `requirements.txt` installed:

```bash
python scripts/create_independent_holdout.py \
  --dataset "Dataset .csv" \
  --output-dir evaluation_private/independent_holdout \
  --test-size 0.20 \
  --random-state 20261206
```

The script creates:

- `train_development.csv`: the only data allowed for preprocessing/model fitting and development validation.
- `holdout_private.csv`: private, untouched holdout rows; do not inspect or use during tuning.
- `holdout_manifest.json`: source and split checksums, row/group counts, and leakage audit.

The output directory is git-ignored. Back it up securely if necessary, but do not upload the holdout CSV to a public repository or CI artifact. The script refuses to overwrite a non-empty output directory so the split is not silently regenerated.

## Required evaluation discipline

1. Create and preserve the split before any new model or threshold selection.
2. Train and tune only on `train_development.csv`. The recommender's own validation split is still development data.
3. Freeze code, model weights, feature weights, query scenarios, relevance definitions, and all thresholds before opening the holdout.
4. Evaluate once on the holdout. Record the frozen commit SHA, dataset/split checksums, environment, and exact command.
5. Report ranking metrics only with the relevance source and denominator. If relevance is generated from catalog fields (cuisine/price/service compatibility), label it **catalog proxy relevance**, not user relevance.
6. Include Precision@K, Recall@K, NDCG@K, MAP@K, catalog coverage, brand coverage, and p50/p95 inference latency where valid labels and a repeatable query set exist. Define how zero-relevant queries are handled.
7. Compare the same query set and candidate pool for popularity, cuisine TF-IDF, weighted Scikit-Learn, PyTorch, and Keras. Do not let one engine receive different filters or candidates.
8. Keep genuine user relevance and satisfaction claims separate. They require consented human ratings or real interaction outcomes; the current catalog has neither.

## Important limitations

- `Canonical_Brand` is a heuristic derived from restaurant names, not an authoritative parent-company ID. A zero-overlap audit proves disjointness only under that heuristic.
- This split is a brand-disjoint catalog holdout, not a temporal test and not evidence of future-market performance.
- Because the source dataset is public in this repository, a determined developer can inspect holdout rows. Treat the holdout as a disciplined local evaluation boundary, not a cryptographically hidden test set.
- The split generator does not produce recommendation metrics and deliberately does not fabricate relevance labels. A separate frozen evaluation runner must be reviewed before calculating scores.
- Do not claim a model is better from offline proxy metrics alone. Human evaluation and/or online A/B evidence is needed for user-impact claims.
