# Human Evaluation Protocol — Restaurant Recommendation Prototype

## Status

**Not yet conducted.** This document defines a small, reproducible human evaluation. It contains no participant responses and must not be described as user-study evidence until real participants complete it.

## Purpose and scope

The study checks whether people find the top-ranked restaurants relevant to a stated query. It complements, but does not replace, the offline catalog proxies in Protocol A and Protocol B.

The dataset contains restaurant metadata and aggregate ratings, not user interaction labels. Do not manufacture clicks, bookings, satisfaction scores, or participant responses.

## Participants and consent

- Recruit at least 5 independent adult volunteers who are comfortable evaluating restaurant suggestions.
- Participation is voluntary. Explain the task, the data collected, the intended use in a student internship project, and that participants may stop at any time.
- Obtain explicit consent before recording any ratings.
- Do not collect names, email addresses, phone numbers, exact home/work addresses, health information, or other sensitive personal data.
- Use random participant codes. Keep the consent record separate from evaluation responses if a formal consent record is required.
- Do not include participants' free-text comments in a public repository without checking and removing identifying details.

## Evaluation design

Use at least 5 realistic query scenarios. Keep the query text, filters, candidate catalog, and displayed result count fixed when comparing strategies.

Suggested scenarios:
1. Cuisine-only: Italian food in a selected city.
2. Cuisine + budget: North Indian food under a stated local-currency budget.
3. Cuisine + service: a cuisine with online delivery required.
4. Multi-constraint: cuisine, city, price tier, and table booking.
5. Broad discovery: a cuisine with no strict city constraint.

For each scenario:
- Generate top-5 lists from two recommendation strategies.
- Hide the strategy names and randomize whether strategy A or B appears first.
- Ask the participant to rate each restaurant independently on a 1–5 relevance scale.
- Ask which list is more useful overall: A, B, or tie.
- Repeat with a balanced set of strategy pairs so that every strategy is compared more than once.
- Do not tell participants which engine is expected to win.

For each CSV comparison, use the exact `strategy_pair` format `strategy_a|strategy_b` (for example, `sklearn|keras`) and set `blind_list_label` to `A` or `B`. Enter the pairwise preference exactly once for each participant/task/query/strategy-pair comparison; leave it blank on the remaining restaurant rows. Each comparison must include ratings from both blind lists.

## Measures

Report these separately:
- Mean and median restaurant relevance rating (1–5), with participant and query counts.
- Pairwise list preference: A win / B win / tie, with denominator.
- Per-query and per-strategy breakdowns.
- Inter-rater agreement or dispersion where sample size permits.
- Missing responses and exclusions.

Do not treat a small convenience sample as representative of all diners. Do not claim statistical significance unless the design, sample size, and analysis support it.

## Data handling

Use the blank human-evaluation CSV template as a response template. Store only random participant codes and study response fields. Enter the pairwise list preference once per participant/task/strategy-pair (for example, on the first row) and leave it blank on the remaining restaurant-rating rows to avoid double-counting. Keep the raw file private; publish only aggregated, de-identified results. Record the number of consenting participants and the evaluation date range in the final report.

## Response analysis

Keep the raw response CSV private. After collecting genuine, consented responses, run:

```bash
python scripts/analyze_human_evaluation.py path/to/private_responses.csv --output-dir reports/human_evaluation
```

The analyzer validates consent, strategy-pair labels, both blind lists, top-five ranks, and one pairwise preference per comparison. It writes aggregate-only strategy, task, pairwise-preference, and summary files; participant codes are not included in the outputs. Fewer than five participants is flagged as a pilot. The analyzer does not calculate statistical significance or claim population representativeness.

## Reporting language

Before data collection: “A human-evaluation protocol has been prepared; no human evaluation has been conducted.”

After real data collection: report the actual sample size, consent process, task design, response counts, aggregation method, and limitations. Never substitute synthetic data for participant feedback.
