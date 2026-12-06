"""Analyze genuine, consented, blinded human relevance evaluations.

Participant response files contain A/B labels only. The separate study key maps those
labels to recommender strategies and must never be shared with participants or committed.
This module never simulates, fabricates, or imputes human responses.

Ranking metrics are calculated only for comparisons with all five relevance ratings
present for each list. Recall@5 is explicitly a pooled-judgment recall: its denominator
is the unique relevant restaurants judged in the two displayed lists, not the full
restaurant catalog. Confidence intervals resample participants as clusters.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

RESPONSE_REQUIRED_COLUMNS = {
    "participant_code",
    "consent_confirmed",
    "task_id",
    "query_id",
    "blind_list_label",
    "restaurant_rank",
    "restaurant_id",
    "relevance_rating_1_to_5",
    "list_preference_A_B_tie",
}
KEY_REQUIRED_COLUMNS = {
    "participant_code",
    "task_id",
    "query_id",
    "strategy_pair",
}
SUPPORTED_STRATEGIES = {"sklearn", "simple_tfidf", "pytorch", "keras", "popularity"}
COMPARISON_KEYS = ["participant_code", "task_id", "query_id", "strategy_pair"]
KEY_JOIN_COLUMNS = ["participant_code", "task_id", "query_id"]
LIST_LABELS = {"A", "B"}
DEFAULT_RELEVANCE_THRESHOLD = 4
DEFAULT_BOOTSTRAP_SAMPLES = 2000


def _parse_strategy_pair(value: Any) -> tuple[str, str]:
    if not isinstance(value, str) or "|" not in value:
        raise ValueError("strategy_pair must use the exact format 'strategy_a|strategy_b'.")
    parts = [part.strip().lower() for part in value.split("|")]
    if len(parts) != 2 or not all(parts) or parts[0] == parts[1]:
        raise ValueError("strategy_pair must contain two different strategy names separated by '|'.")
    unknown = set(parts) - SUPPORTED_STRATEGIES
    if unknown:
        raise ValueError(f"Unsupported strategy name(s) in strategy_pair: {sorted(unknown)}.")
    return parts[0], parts[1]


def _read_csv(path: str | Path, description: str) -> pd.DataFrame:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"{description} CSV does not exist: {source}")
    frame = pd.read_csv(source, dtype=str, keep_default_na=False)
    if frame.empty:
        raise ValueError(f"{description} CSV is empty: {source}")
    return frame


def _attach_strategy_key(
    data: pd.DataFrame,
    study_key_path: str | Path | None,
) -> pd.DataFrame:
    """Attach hidden A/B-to-strategy mapping; retain legacy direct-pair input support."""
    if study_key_path is None:
        if "strategy_pair" not in data.columns:
            raise ValueError(
                "The blinded response file has no strategy_pair column. Supply the private "
                "facilitator key with --study-key; never give that key to participants."
            )
        return data

    key = _read_csv(study_key_path, "Private study key")
    missing = KEY_REQUIRED_COLUMNS - set(key.columns)
    if missing:
        raise ValueError(f"Private study key is missing columns: {sorted(missing)}.")
    for column in KEY_JOIN_COLUMNS + ["strategy_pair"]:
        key[column] = key[column].astype(str).str.strip()
        if key[column].eq("").any():
            raise ValueError(f"Private study key contains blank values in {column}.")
    if key.duplicated(KEY_JOIN_COLUMNS).any():
        raise ValueError("Private study key contains duplicate participant/task/query mappings.")

    for pair in key["strategy_pair"].unique():
        _parse_strategy_pair(pair)

    if "strategy_pair" in data.columns:
        supplied = data["strategy_pair"].astype(str).str.strip()
        if supplied.ne("").any():
            raise ValueError(
                "Do not put strategy_pair in participant responses when --study-key is supplied. "
                "Keep the mapping only in the private facilitator key."
            )
        data = data.drop(columns=["strategy_pair"])

    merged = data.merge(
        key[KEY_JOIN_COLUMNS + ["strategy_pair"]],
        on=KEY_JOIN_COLUMNS,
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    unmatched = merged["_merge"].ne("both")
    if unmatched.any():
        examples = merged.loc[unmatched, KEY_JOIN_COLUMNS].head(3).to_dict("records")
        raise ValueError(f"Some responses have no matching private study-key entry: {examples}.")
    return merged.drop(columns=["_merge"])


def _cluster_bootstrap_ci(
    frame: pd.DataFrame,
    value_column: str,
    n_boot: int,
    seed: int,
) -> tuple[float | None, float | None, int]:
    """Percentile CI over participant-level means; participants are the resampling unit."""
    usable = frame[["participant_code", value_column]].copy()
    usable[value_column] = pd.to_numeric(usable[value_column], errors="coerce")
    usable = usable.dropna(subset=[value_column])
    per_participant = (
        usable.groupby("participant_code", sort=True)[value_column].mean().to_numpy(dtype=float)
    )
    n_participants = len(per_participant)
    if n_participants < 2 or n_boot < 100:
        return None, None, n_participants

    rng = np.random.default_rng(seed)
    sampled = rng.choice(
        per_participant,
        size=(n_boot, n_participants),
        replace=True,
    ).mean(axis=1)
    low, high = np.percentile(sampled, [2.5, 97.5])
    return float(low), float(high), n_participants


def _ndcg_at_5(ratings: np.ndarray) -> float:
    """NDCG@5 with graded gains 2**(rating - 1) - 1 and logarithmic rank discount."""
    values = np.asarray(ratings, dtype=float)
    if values.shape != (5,) or not np.isfinite(values).all():
        raise ValueError("NDCG@5 requires exactly five finite relevance ratings.")
    discounts = np.log2(np.arange(2, 7, dtype=float))
    gains = np.power(2.0, values - 1.0) - 1.0
    dcg = float(np.sum(gains / discounts))
    ideal_gains = np.sort(gains)[::-1]
    idcg = float(np.sum(ideal_gains / discounts))
    return dcg / idcg if idcg > 0 else float("nan")


def _format_ci(low: float | None, high: float | None) -> str:
    if low is None or high is None:
        return ""
    return f"[{low:.4f}, {high:.4f}]"


def _write_markdown_report(
    path: Path,
    summary: dict[str, Any],
    strategy_summary: pd.DataFrame,
    pairwise_summary: pd.DataFrame,
) -> None:
    def format_stat(value: Any, ci: Any) -> str:
        if pd.isna(value):
            return "NA"
        ci_text = str(ci).strip()
        return f"{float(value):.3f} {ci_text}" if ci_text else f"{float(value):.3f} (CI unavailable)"

    lines = [
        "# Human recommendation relevance pilot report",
        "",
        f"- Consented participants: **{summary['consented_participant_count']}**",
        f"- Comparisons: **{summary['comparison_count']}**",
        f"- Scenarios: **{summary['task_count']}**",
        f"- Fully rated A/B comparisons: **{summary['complete_comparison_count']}**",
        f"- Relevance threshold: **{summary['relevance_threshold']} / 5**",
        f"- Study dates: **{summary['study_date_start'] or 'not recorded'}** to **{summary['study_date_end'] or 'not recorded'}**",
        "",
        "## Strategy-level results",
        "",
        "| Strategy | Mean relevance (95% CI) | Precision@5 (95% CI) | Pooled-judgment Recall@5 (95% CI) | NDCG@5 (95% CI) |",
        "|---|---:|---:|---:|---:|",
    ]
    if strategy_summary.empty:
        lines.append("| No complete ratings | — | — | — | — |")
    else:
        for _, row in strategy_summary.iterrows():
            lines.append(
                f"| {row['strategy']} "
                f"| {format_stat(row['relevance_mean'], row['relevance_mean_ci95'])} "
                f"| {format_stat(row['precision_at_5_mean'], row['precision_at_5_ci95'])} "
                f"| {format_stat(row['pooled_judgment_recall_at_5_mean'], row['pooled_judgment_recall_at_5_ci95'])} "
                f"| {format_stat(row['ndcg_at_5_mean'], row['ndcg_at_5_ci95'])} |"
            )
    lines.extend(
        [
            "",
            "Confidence intervals are participant-cluster bootstrap percentile intervals and are included in strategy_summary.csv and pairwise_summary.csv. They are descriptive uncertainty summaries, not significance tests.",
            "",
            "## Direct pairwise preferences",
            "",
            "| Canonical strategy 1 | Canonical strategy 2 | Strategy 1 wins | Strategy 2 wins | Ties | Strategy 1 win rate (95% CI, ties excluded) | Tie rate (95% CI) |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    if pairwise_summary.empty:
        lines.append("| No comparisons | — | — | — | — | — | — |")
    else:
        for _, row in pairwise_summary.iterrows():
            rate = row["a_win_rate_excluding_ties"]
            rate_text = "—" if pd.isna(rate) else f"{rate:.1%}"
            rate_ci = str(row["a_win_rate_excluding_ties_ci95"]).strip() or "(CI unavailable)"
            tie_rate = row["tie_rate"]
            tie_text = "—" if pd.isna(tie_rate) else f"{tie_rate:.1%}"
            tie_ci = str(row["tie_rate_ci95"]).strip() or "(CI unavailable)"
            lines.append(
                f"| {row['strategy_a']} | {row['strategy_b']} | {row['strategy_a_wins']} "
                f"| {row['strategy_b_wins']} | {row['ties']} | {rate_text} {rate_ci} | {tie_text} {tie_ci} |"
            )
    lines.extend(
        [
            "",
            "## Interpretation and limitations",
            "",
            "- This is a small, voluntary convenience-sample pilot. Five participants are a pilot minimum, not a sample that supports population-wide conclusions.",
            "- Participants rated only the restaurants shown in the compared top-five lists. Unshown catalog items were not judged.",
            "- Recall@5 is pooled-judgment recall over unique relevant restaurants found in the two displayed lists. It is not recall over the full catalog.",
            "- Relevance is operationalized as a participant rating at or above the configured threshold for Precision@5. NDCG@5 uses graded gains of 2^(rating - 1) - 1.",
            "- Shared restaurants appearing in both lists must receive the same rating in both rows. The analyzer checks this.",
            "- Pairwise wins are aggregated by canonical model pair after unblinding; randomized participant-facing A/B orientation is mapped back to strategy names. The report's canonical strategy 1/2 labels are not the participant-facing A/B labels.",
            "- Results are descriptive. No hypothesis tests, causal claims, conversion claims, or population-representativeness claims are made.",
            "- Do not publish raw response files, participant codes, or the private study key.",
            "",
            f"Evidence status: **{summary['evidence_level']}**.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def analyze_human_evaluation(
    csv_path: str | Path,
    study_key_path: str | Path | None = None,
    relevance_threshold: int = DEFAULT_RELEVANCE_THRESHOLD,
    n_boot: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = 42,
) -> dict[str, Any]:
    """Validate genuine responses and return aggregate-only human relevance metrics."""
    if isinstance(relevance_threshold, bool) or relevance_threshold not in {2, 3, 4, 5}:
        raise ValueError("relevance_threshold must be an integer from 2 through 5.")
    if n_boot < 100:
        raise ValueError("n_boot must be at least 100.")

    source = Path(csv_path)
    raw = _read_csv(source, "Human-evaluation response")
    missing_columns = RESPONSE_REQUIRED_COLUMNS - set(raw.columns)
    if missing_columns:
        raise ValueError(f"Response CSV is missing required columns: {sorted(missing_columns)}.")

    consent_values = raw["consent_confirmed"].astype(str).str.strip().str.casefold()
    allowed_consent = {"true", "1", "yes", "false", "0", "no", ""}
    invalid_consent = ~consent_values.isin(allowed_consent)
    if invalid_consent.any():
        raise ValueError("consent_confirmed must be true/false, yes/no, 1/0, or blank.")
    normalized_consent = consent_values.isin({"true", "1", "yes"})
    consent_by_participant = raw.assign(_consented=normalized_consent).groupby("participant_code")["_consented"].nunique()
    if (consent_by_participant > 1).any():
        raise ValueError("Consent status must be consistent across every row for a participant.")
    consented_mask = normalized_consent
    excluded_unconsented_rows = int((~consented_mask).sum())
    data = raw.loc[consented_mask].copy()
    if data.empty:
        raise ValueError("No rows have confirmed consent; no report was produced.")

    for col in KEY_JOIN_COLUMNS + ["blind_list_label"]:
        data[col] = data[col].astype(str).str.strip()
        if data[col].eq("").any():
            raise ValueError(f"Blank values are not permitted in {col} for consented response rows.")

    data["blind_list_label"] = data["blind_list_label"].str.upper()
    if not data["blind_list_label"].isin(LIST_LABELS).all():
        raise ValueError("blind_list_label must be A or B.")

    data = _attach_strategy_key(data, study_key_path)
    pair_map: dict[str, tuple[str, str]] = {}
    for value in data["strategy_pair"].unique():
        pair_map[value] = _parse_strategy_pair(value)

    data["restaurant_rank_numeric"] = pd.to_numeric(data["restaurant_rank"], errors="coerce")
    if data["restaurant_rank_numeric"].isna().any():
        raise ValueError("restaurant_rank must contain positive integers from 1 through 5.")
    if (
        (data["restaurant_rank_numeric"] < 1).any()
        or (data["restaurant_rank_numeric"] > 5).any()
        or (data["restaurant_rank_numeric"] % 1 != 0).any()
    ):
        raise ValueError("restaurant_rank must contain positive integers from 1 through 5.")

    data["restaurant_id_numeric"] = pd.to_numeric(data["restaurant_id"], errors="coerce")
    if (
        data["restaurant_id_numeric"].isna().any()
        or (data["restaurant_id_numeric"] < 1).any()
        or (data["restaurant_id_numeric"] % 1 != 0).any()
    ):
        raise ValueError("restaurant_id must contain positive integer IDs.")

    raw_ratings = data["relevance_rating_1_to_5"].astype(str).str.strip()
    data["rating"] = pd.to_numeric(raw_ratings.replace("", pd.NA), errors="coerce")
    invalid_rating = raw_ratings.ne("") & data["rating"].isna()
    if invalid_rating.any():
        raise ValueError("Non-numeric relevance_rating_1_to_5 value found.")
    rated = data["rating"].notna()
    if (
        ((data.loc[rated, "rating"] < 1) | (data.loc[rated, "rating"] > 5)).any()
        or (data.loc[rated, "rating"] % 1 != 0).any()
    ):
        raise ValueError("relevance_rating_1_to_5 must be an integer from 1 through 5.")

    if "study_date" in data.columns:
        dates = data["study_date"].astype(str).str.strip()
        data["study_date_parsed"] = pd.to_datetime(dates.replace("", pd.NA), errors="coerce")
        invalid_dates = dates.ne("") & data["study_date_parsed"].isna()
        if invalid_dates.any():
            raise ValueError("study_date must use a valid date such as YYYY-MM-DD.")
    else:
        data["study_date_parsed"] = pd.NaT

    duplicate_key = COMPARISON_KEYS + ["blind_list_label", "restaurant_rank_numeric"]
    if data.duplicated(duplicate_key).any():
        raise ValueError("Duplicate restaurant rank/list rows found within a participant comparison.")

    data["strategy_a"] = data["strategy_pair"].map(lambda value: pair_map[value][0])
    data["strategy_b"] = data["strategy_pair"].map(lambda value: pair_map[value][1])
    data["strategy"] = np.where(
        data["blind_list_label"].eq("A"),
        data["strategy_a"],
        data["strategy_b"],
    )

    preference_rows: list[dict[str, Any]] = []
    list_metric_rows: list[dict[str, Any]] = []
    incomplete_comparison_count = 0
    complete_comparison_count = 0
    missing_rating_count = int((~rated).sum())

    for key, group in data.groupby(COMPARISON_KEYS, sort=True, dropna=False):
        if set(group["blind_list_label"]) != LIST_LABELS:
            raise ValueError("Each comparison must contain both blind lists A and B.")

        for _label, label_group in group.groupby("blind_list_label", sort=True):
            ranks = sorted(label_group["restaurant_rank_numeric"].astype(int).tolist())
            if ranks != [1, 2, 3, 4, 5]:
                raise ValueError(
                    "Each comparison list must contain exactly one restaurant at each rank 1 through 5."
                )
            if label_group["restaurant_id_numeric"].duplicated().any():
                raise ValueError("A restaurant_id may appear only once within a single blind list.")

        preferences = group["list_preference_A_B_tie"].astype(str).str.strip().str.casefold()
        preferences = preferences[preferences.ne("")]
        if len(preferences) != 1:
            raise ValueError(
                "Each consented participant/task/query/strategy comparison must contain exactly "
                "one non-empty list_preference_A_B_tie value."
            )
        preference = preferences.iloc[0]
        if preference not in {"a", "b", "tie"}:
            raise ValueError("list_preference_A_B_tie must be A, B, or tie.")

        strategy_a, strategy_b = pair_map[str(key[3])]
        outcome = preference.upper()
        # Canonicalize the model pair so randomized A/B orientation does not split
        # one head-to-head comparison into separate rows. Outcome now refers to
        # the canonical strategy_a / strategy_b order, not the blind A/B labels.
        if strategy_a > strategy_b:
            strategy_a, strategy_b = strategy_b, strategy_a
            outcome = {"A": "B", "B": "A", "TIE": "TIE"}[outcome]
        preference_rows.append(
            {
                "strategy_a": strategy_a,
                "strategy_b": strategy_b,
                "outcome": outcome,
                "participant_code": key[0],
                "task_id": key[1],
            }
        )

        # If the same restaurant is shown in both lists, ask for one consistent judgment.
        shared = group[group["restaurant_id_numeric"].duplicated(keep=False)]
        for restaurant_id, repeated in shared.groupby("restaurant_id_numeric"):
            shared_ratings = repeated["rating"].dropna().unique()
            if len(shared_ratings) > 1:
                raise ValueError(
                    f"Shared restaurant_id {int(restaurant_id)} has conflicting ratings across A/B lists."
                )

        comparison_complete = True
        group_metric_rows: list[dict[str, Any]] = []
        pooled_relevant_ids = set(
            group.loc[group["rating"].ge(relevance_threshold), "restaurant_id_numeric"].astype(int).tolist()
        )
        for label in ("A", "B"):
            label_group = group[group["blind_list_label"].eq(label)].sort_values("restaurant_rank_numeric")
            complete = bool(label_group["rating"].notna().all() and len(label_group) == 5)
            comparison_complete = comparison_complete and complete
            strategy = strategy_a if label == "A" else strategy_b
            if complete:
                ratings = label_group["rating"].to_numpy(dtype=float)
                relevant_ids = set(
                    label_group.loc[label_group["rating"].ge(relevance_threshold), "restaurant_id_numeric"]
                    .astype(int)
                    .tolist()
                )
                precision = float(np.mean(ratings >= relevance_threshold))
                recall = (
                    float(len(relevant_ids) / len(pooled_relevant_ids))
                    if pooled_relevant_ids
                    else float("nan")
                )
                ndcg = _ndcg_at_5(ratings)
                list_metric = {
                    "strategy": strategy,
                    "participant_code": key[0],
                    "task_id": key[1],
                    "relevance_mean": float(np.mean(ratings)),
                    "precision_at_5": precision,
                    "pooled_judgment_recall_at_5": recall,
                    "ndcg_at_5": ndcg,
                    "rating_count": 5,
                }
                group_metric_rows.append(list_metric)
        if comparison_complete:
            list_metric_rows.extend(group_metric_rows)
            complete_comparison_count += 1
        else:
            incomplete_comparison_count += 1

    preference_df = pd.DataFrame(preference_rows)
    list_metrics_df = pd.DataFrame(
        list_metric_rows,
        columns=[
            "strategy", "participant_code", "task_id", "relevance_mean",
            "precision_at_5", "pooled_judgment_recall_at_5", "ndcg_at_5", "rating_count",
        ],
    )

    def summarize_lists(frame: pd.DataFrame, group_columns: list[str], seed_offset: int) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for group_key, group in frame.groupby(group_columns, sort=True, dropna=False):
            if not isinstance(group_key, tuple):
                group_key = (group_key,)
            record = dict(zip(group_columns, group_key, strict=True))
            record.update(
                {
                    "list_count": int(len(group)),
                    "participant_count": int(group["participant_code"].nunique()),
                    "relevance_mean": float(group["relevance_mean"].mean()),
                    "relevance_median": float(group["relevance_mean"].median()),
                    "precision_at_5_mean": float(group["precision_at_5"].mean()),
                    "pooled_judgment_recall_at_5_mean": float(group["pooled_judgment_recall_at_5"].mean()),
                    "ndcg_at_5_mean": float(group["ndcg_at_5"].mean()),
                    "metric_participant_count": int(group["participant_code"].nunique()),
                }
            )
            for metric_index, metric in enumerate(
                ["relevance_mean", "precision_at_5", "pooled_judgment_recall_at_5", "ndcg_at_5"]
            ):
                low, high, n_ci = _cluster_bootstrap_ci(
                    group,
                    metric,
                    n_boot=n_boot,
                    seed=seed + seed_offset + metric_index,
                )
                record[f"{metric}_ci95"] = _format_ci(low, high)
                record[f"{metric}_ci95_n_participants"] = n_ci
            rows.append(record)
        return pd.DataFrame(rows)

    strategy_summary = summarize_lists(list_metrics_df, ["strategy"], 100)
    per_task_summary = summarize_lists(list_metrics_df, ["task_id", "strategy"], 200)

    pairwise_rows: list[dict[str, Any]] = []
    for pair, group in preference_df.groupby(["strategy_a", "strategy_b"], sort=True):
        non_tie = group[group["outcome"].ne("TIE")].copy()
        non_tie["a_win_indicator"] = non_tie["outcome"].eq("A").astype(float)
        group["tie_indicator"] = group["outcome"].eq("TIE").astype(float)
        a_low, a_high, a_n = _cluster_bootstrap_ci(
            non_tie,
            "a_win_indicator",
            n_boot=n_boot,
            seed=seed + 300 + len(pairwise_rows),
        )
        tie_low, tie_high, tie_n = _cluster_bootstrap_ci(
            group,
            "tie_indicator",
            n_boot=n_boot,
            seed=seed + 500 + len(pairwise_rows),
        )
        a_wins = int(group["outcome"].eq("A").sum())
        b_wins = int(group["outcome"].eq("B").sum())
        ties = int(group["outcome"].eq("TIE").sum())
        denominator = a_wins + b_wins
        pairwise_rows.append(
            {
                "strategy_a": pair[0],
                "strategy_b": pair[1],
                "comparison_count": int(len(group)),
                "participant_count": int(group["participant_code"].nunique()),
                "strategy_a_wins": a_wins,
                "strategy_b_wins": b_wins,
                "ties": ties,
                "a_win_rate_excluding_ties": float(a_wins / denominator) if denominator else np.nan,
                "a_win_rate_excluding_ties_ci95": _format_ci(a_low, a_high),
                "a_win_ci95_participant_count": a_n,
                "tie_rate": float(ties / len(group)) if len(group) else np.nan,
                "tie_rate_ci95": _format_ci(tie_low, tie_high),
                "tie_ci95_participant_count": tie_n,
            }
        )
    pairwise_summary = pd.DataFrame(pairwise_rows)

    participant_count = int(data["participant_code"].nunique())
    date_values = data["study_date_parsed"].dropna() if "study_date_parsed" in data else pd.Series(dtype="datetime64[ns]")
    complete_list_count = int(len(list_metric_rows))
    strategy_count = int(data["strategy"].nunique())
    summary = {
        "consented_participant_count": participant_count,
        "comparison_count": int(len(preference_rows)),
        "task_count": int(data["task_id"].nunique()),
        "query_count": int(data["query_id"].nunique()),
        "strategy_count": strategy_count,
        "valid_rating_count": int(rated.sum()),
        "missing_rating_count": missing_rating_count,
        "excluded_unconsented_row_count": excluded_unconsented_rows,
        "complete_comparison_count": complete_comparison_count,
        "incomplete_comparison_count": incomplete_comparison_count,
        "complete_list_count": complete_list_count,
        "minimum_five_participant_target_met": participant_count >= 5,
        "relevance_threshold": int(relevance_threshold),
        "ranking_metrics": {
            "precision_at_5": "fraction of the five displayed items rated at or above the configured relevance threshold",
            "pooled_judgment_recall_at_5": (
                "unique relevant restaurant IDs in one list divided by unique relevant restaurant IDs "
                "judged across the two displayed lists for the same participant/query"
            ),
            "ndcg_at_5": "graded NDCG with gain 2**(rating - 1) - 1; rating 1 has zero gain",
        },
        "confidence_intervals": (
            "95% percentile bootstrap intervals resampling participant-level means; not significance tests"
        ),
        "statistical_significance_tested": False,
        "study_date_start": date_values.min().date().isoformat() if not date_values.empty else None,
        "study_date_end": date_values.max().date().isoformat() if not date_values.empty else None,
        "evidence_level": "small_convenience_sample_pilot_descriptive_only",
        "interpretation": (
            "Descriptive feedback from consenting volunteers only. Five participants are a pilot minimum, "
            "not evidence of population representativeness. No user satisfaction, booking, conversion, or "
            "full-catalog recall claim is supported."
        ),
    }

    return {
        "summary": summary,
        "strategy_summary": strategy_summary,
        "per_task_summary": per_task_summary,
        "pairwise_summary": pairwise_summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("responses_csv", type=Path, help="Private, consented A/B response CSV")
    parser.add_argument(
        "--study-key",
        type=Path,
        default=None,
        help="Private facilitator mapping CSV produced by prepare_human_evaluation.py",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports/human_evaluation"))
    parser.add_argument("--relevance-threshold", type=int, default=DEFAULT_RELEVANCE_THRESHOLD)
    parser.add_argument("--bootstrap-samples", type=int, default=DEFAULT_BOOTSTRAP_SAMPLES)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    result = analyze_human_evaluation(
        args.responses_csv,
        study_key_path=args.study_key,
        relevance_threshold=args.relevance_threshold,
        n_boot=args.bootstrap_samples,
        seed=args.seed,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(result["summary"], indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    for key in ("strategy_summary", "per_task_summary", "pairwise_summary"):
        result[key].to_csv(args.output_dir / f"{key}.csv", index=False)
    _write_markdown_report(
        args.output_dir / "report.md",
        result["summary"],
        result["strategy_summary"],
        result["pairwise_summary"],
    )
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False, allow_nan=False))
    if not result["summary"]["minimum_five_participant_target_met"]:
        print("WARNING: Fewer than five consenting participants; treat the results as an incomplete pilot.")
    else:
        print("NOTE: Five participants is a pilot minimum, not a representative or conclusive sample.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
