# Human Evaluation Protocol — Restaurant Recommendation Prototype

## Status

**Not yet conducted.** The repository now contains tools to prepare blinded participant packets and analyze genuine responses, but it contains no participant responses and no human-study results. Do not describe any offline proxy benchmark as evidence of human relevance.

## Purpose and scope

The study asks whether people find the top-five restaurant lists relevant to five realistic search scenarios. It complements Protocol A and Protocol B, which remain catalog/preference proxies. The supplied catalog has no real clicks, bookings, orders, or post-visit satisfaction labels.

This is a small pilot for qualitative product feedback and an initial comparison of ranking engines. It is not a representative consumer study.

## Participants, consent and privacy

- Recruit at least five independent adult volunteers who are comfortable evaluating the suggestions.
- Participation is voluntary. Explain the study purpose, what responses will be collected, how the results will be used, and that participants may stop at any time.
- Obtain explicit informed consent before recording or analyzing any response. Do not set consent_confirmed to true on behalf of a participant.
- Use generated participant codes only. Keep any code-to-person contact sheet (if one is needed to organize sessions) separate from study files and never commit or publish it.
- Do not collect names, email addresses, phone numbers, exact home/work addresses, health information, or other identifying or sensitive information in the response CSV.
- Keep participant packets, response CSVs, facilitator manifest, and study_key.csv in a private directory. The repository .gitignore excludes the default private study directory and common response/key filenames.
- Publish aggregate summaries only. Never publish raw responses, participant codes, or the unblinding key.

## Prepare blinded packets

Run this locally after building or checking out a trusted schema-2.2 artifact bundle:

```bash
python scripts/prepare_human_evaluation.py \
  --artifacts artifacts \
  --output-dir private/human_evaluation_study \
  --participants 5 \
  --seed 42
```

The generator:
- Loads the trusted artifact bundle and checks its integrity using the existing loader.
- Uses five fixed scenarios: Italian/pizza delivery in New Delhi; Japanese/sushi with table booking; cafes and desserts in Gurgaon; North Indian/Mughlai family dining in New Delhi; and mixed-cuisine dining in London.
- Creates five comparisons per participant, each containing two top-five lists.
- Rotates a balanced five-pair comparison schedule across participants and scenarios, and randomizes A/B orientation and scenario order.
- Writes one blinded CSV packet per participant under participants/; it contains restaurant facts and A/B labels but no strategy names or recommendation scores.
- Writes study_key.csv and facilitator_manifest.csv separately for the facilitator. Never give either file to participants.
- Stops instead of silently producing a comparison if either strategy cannot return five recommendations for a scenario.

Give each volunteer only their packet and PARTICIPANT_INSTRUCTIONS.md. Keep FACILITATOR_INSTRUCTIONS.md and study_key.csv private. The participant packet is a CSV that can be opened in a spreadsheet application; the facilitator may transfer the same blinded lists to a survey form provided the A/B labels, restaurant ranks, and restaurant IDs are preserved.

The five pairings are:
1. popularity vs simple_tfidf
2. simple_tfidf vs sklearn
3. sklearn vs pytorch
4. pytorch vs keras
5. keras vs popularity

Each participant sees each pair once, while the pair assigned to a scenario rotates across participants. The actual strategy names are not shown to the participant.

## Participant task

For each scenario, participants see list A and list B, each with five restaurants. Keep the prompt, restaurant details, top-five count, and list ordering unchanged.

- Rate every restaurant independently from 1 (not relevant to the stated request) to 5 (highly relevant).
- Choose which complete list is more useful overall: A, B, or tie.
- Enter the list preference exactly once per comparison; leave the other rows for that query blank.
- If shared_across_lists is true, the same restaurant appears in both lists. Give it the same rating in both rows.
- Prices are shown in local currency. Rows with price_is_estimate=true use an estimated price and must not be interpreted as a confirmed menu price.
- Record study_date in YYYY-MM-DD format.
- Record the same consent_confirmed value on every row in a participant packet: true only after explicit agreement; false or blank otherwise.

The generated packet includes one row per restaurant occurrence. The response columns are:
- participant_code
- consent_confirmed
- study_date
- task_id
- query_id
- blind_list_label (A or B)
- restaurant_rank (1 through 5)
- restaurant_id
- relevance_rating_1_to_5 (integer 1 through 5)
- list_preference_A_B_tie (A, B, or tie, entered once per comparison)

The response template header is also available in human_evaluation_template.csv. The packet may contain extra descriptive columns; the analyzer ignores those.

## Analyze real responses

Combine the completed participant packets into one private CSV. Do not add strategy names to that response CSV. Use the facilitator-only study key to unblind A/B labels after collection:

```bash
python scripts/analyze_human_evaluation.py \
  private/consented_responses.csv \
  --study-key private/human_evaluation_study/study_key.csv \
  --output-dir reports/human_evaluation \
  --relevance-threshold 4 \
  --bootstrap-samples 2000 \
  --seed 42
```

The analyzer validates consent, private-key coverage, both A/B lists, five unique ranked items per list, rating ranges, a single pairwise preference per comparison, and consistent ratings for restaurants shared across A/B. Incomplete rating comparisons remain visible in the summary but are excluded from ranking metrics; pairwise list preferences remain reportable when valid.

It writes aggregate-only outputs:
- summary.json: participant, comparison, scenario, rating completeness, study-date range, evaluation scope, and evidence-level metadata.
- strategy_summary.csv: mean/median relevance and Precision@5, pooled-judgment Recall@5, NDCG@5, with confidence intervals.
- per_task_summary.csv: the same metrics broken down by scenario and strategy.
- pairwise_summary.csv: A wins, B wins, ties, A win rate excluding ties, and uncertainty intervals.
- report.md: an evaluator-facing summary with metric definitions and limitations.

## Metric definitions

- **Relevant item:** a restaurant rated at or above 4 by default. The threshold can be changed from 2 to 5 using --relevance-threshold.
- **Precision@5:** relevant items in a strategy's displayed top five divided by five.
- **Pooled-judgment Recall@5:** unique relevant restaurant IDs in a strategy's top five divided by unique relevant restaurant IDs judged across the two displayed lists for that participant and scenario. This is a judged-pool metric, not recall over every restaurant in the catalog.
- **NDCG@5:** ranked gain using 2^rating - 1 and logarithmic rank discount. It uses the full 1–5 relevance scale.
- **Pairwise preference:** counts wins and ties by model pair. After unblinding, the analyzer canonicalizes strategy-pair order and maps each A/B vote back to the corresponding strategy, so randomized list orientation does not split one head-to-head comparison.
- **95% confidence intervals:** percentile bootstrap over participant-level means, resampling participants as clusters. With five participants, intervals are coarse and descriptive, not proof of significance.

The analyzer does not run hypothesis tests or claim statistical significance. Five participants are a pilot minimum, not a conclusive or representative sample. Recruitment from a single friend/classroom group, familiarity with the listed restaurants, country coverage, and order/context effects may all bias results.

## Reporting language

Before data collection: “A blinded human-evaluation protocol and analysis tool have been prepared; no human evaluation has been conducted.”

After a pilot: report actual consenting participant count, study-date range, number of complete comparisons, number of missing ratings, the exact ranking-metric definitions, the bootstrap unit, and all limitations. Use wording such as “pilot participants rated these lists…” rather than “customers prefer…” or “the recommender improves conversion.” Never fabricate, infer, or impute participant responses.
