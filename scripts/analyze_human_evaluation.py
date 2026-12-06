"""Aggregate genuine, consented human-evaluation responses without exposing participant codes.

This tool does not create, simulate, or impute participant responses. It refuses to
produce a report from an empty response file and writes aggregate-only outputs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

REQUIRED_COLUMNS = {
    "participant_code",
    "consent_confirmed",
    "task_id",
    "query_id",
    "strategy_pair",
    "blind_list_label",
    "restaurant_rank",
    "restaurant_id",
    "relevance_rating_1_to_5",
    "list_preference_A_B_tie",
}
SUPPORTED_STRATEGIES = {"sklearn", "simple_tfidf", "pytorch", "keras", "popularity"}
COMPARISON_KEYS = ["participant_code", "task_id", "query_id", "strategy_pair"]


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


def analyze_human_evaluation(csv_path: str | Path) -> dict[str, Any]:
    """Validate responses and return privacy-preserving aggregate tables and summary."""
    source = Path(csv_path)
    if not source.is_file():
        raise FileNotFoundError(f"Human-evaluation response CSV does not exist: {source}")
    raw = pd.read_csv(source, dtype=str, keep_default_na=False)
    missing_columns = REQUIRED_COLUMNS - set(raw.columns)
    if missing_columns:
        raise ValueError(f"Response CSV is missing required columns: {sorted(missing_columns)}.")
    if raw.empty:
        raise ValueError("No human-evaluation responses found; no report was produced.")

    consent_values = raw["consent_confirmed"].astype(str).str.strip().str.casefold()
    consented_mask = consent_values.isin({"true", "1", "yes"})
    excluded_unconsented_rows = int((~consented_mask).sum())
    data = raw.loc[consented_mask].copy()
    if data.empty:
        raise ValueError("No rows have confirmed consent; no report was produced.")

    for col in ("participant_code", "task_id", "query_id", "strategy_pair", "blind_list_label"):
        data[col] = data[col].astype(str).str.strip()
        if data[col].eq("").any():
            raise ValueError(f"Blank values are not permitted in {col} for consented response rows.")

    pair_map: dict[str, tuple[str, str]] = {}
    for value in data["strategy_pair"].unique():
        pair_map[value] = _parse_strategy_pair(value)

    labels = data["blind_list_label"].str.upper()
    if not labels.isin({"A", "B"}).all():
        raise ValueError("blind_list_label must be A or B.")
    data["blind_list_label"] = labels

    data["restaurant_rank_numeric"] = pd.to_numeric(data["restaurant_rank"], errors="coerce")
    data["restaurant_id_numeric"] = pd.to_numeric(data["restaurant_id"], errors="coerce")
    if data["restaurant_rank_numeric"].isna().any() or (data["restaurant_rank_numeric"] < 1).any():
        raise ValueError("restaurant_rank must contain positive integers.")
    if (data["restaurant_rank_numeric"] % 1 != 0).any() or (data["restaurant_rank_numeric"] > 5).any():
        raise ValueError("restaurant_rank must be an integer from 1 through 5.")
    if data["restaurant_id_numeric"].isna().any() or (data["restaurant_id_numeric"] < 1).any():
        raise ValueError("restaurant_id must contain positive numeric IDs.")
    if (data["restaurant_id_numeric"] % 1 != 0).any():
        raise ValueError("restaurant_id must contain positive integer IDs.")

    raw_ratings = data["relevance_rating_1_to_5"].str.strip()
    data["rating"] = pd.to_numeric(raw_ratings.replace("", pd.NA), errors="coerce")
    invalid_rating = raw_ratings.ne("") & data["rating"].isna()
    if invalid_rating.any():
        raise ValueError("Non-numeric relevance_rating_1_to_5 value found.")
    rated = data["rating"].notna()
    if ((data.loc[rated, "rating"] < 1) | (data.loc[rated, "rating"] > 5)).any():
        raise ValueError("relevance_rating_1_to_5 must be between 1 and 5.")
    missing_rating_count = int((~rated).sum())
    if not rated.any():
        raise ValueError("No valid relevance ratings were supplied; no report was produced.")

    data["strategy_a"] = data["strategy_pair"].map(lambda value: pair_map[value][0])
    data["strategy_b"] = data["strategy_pair"].map(lambda value: pair_map[value][1])
    data["strategy"] = data.apply(
        lambda row: row["strategy_a"] if row["blind_list_label"] == "A" else row["strategy_b"],
        axis=1,
    )

    duplicate_key = COMPARISON_KEYS + ["blind_list_label", "restaurant_rank_numeric"]
    if data.duplicated(duplicate_key).any():
        raise ValueError("Duplicate restaurant rank/list rows found within a participant comparison.")

    valid_rows = data.loc[rated].copy()
    strategy_summary = (
        valid_rows.groupby("strategy", as_index=False)
        .agg(
            relevance_mean=("rating", "mean"),
            relevance_median=("rating", "median"),
            rating_count=("rating", "size"),
            participant_count=("participant_code", "nunique"),
            task_count=("task_id", "nunique"),
        )
        .sort_values("strategy")
        .reset_index(drop=True)
    )
    per_task_summary = (
        valid_rows.groupby(["task_id", "strategy"], as_index=False)
        .agg(
            relevance_mean=("rating", "mean"),
            relevance_median=("rating", "median"),
            rating_count=("rating", "size"),
            participant_count=("participant_code", "nunique"),
        )
        .sort_values(["task_id", "strategy"])
        .reset_index(drop=True)
    )

    preference_rows: list[dict[str, Any]] = []
    for key, group in data.groupby(COMPARISON_KEYS, sort=True, dropna=False):
        if set(group["blind_list_label"]) != {"A", "B"}:
            raise ValueError("Each comparison must contain ratings for both blind lists A and B.")
        preferences = group["list_preference_A_B_tie"].astype(str).str.strip().str.casefold()
        preferences = preferences[preferences.ne("")]
        if len(preferences) != 1:
            raise ValueError(
                "Each consented participant/task/query/strategy-pair comparison must contain "
                "exactly one non-empty list_preference_A_B_tie value."
            )
        preference = preferences.iloc[0]
        if preference not in {"a", "b", "tie"}:
            raise ValueError("list_preference_A_B_tie must be A, B, or tie.")
        strategy_a, strategy_b = pair_map[str(key[3])]
        preference_rows.append(
            {
                "strategy_a": strategy_a,
                "strategy_b": strategy_b,
                "outcome": preference.upper(),
                "participant_code": key[0],
                "task_id": key[1],
            }
        )
    preferences_df = pd.DataFrame(preference_rows)
    pairwise_summary = (
        preferences_df.groupby(["strategy_a", "strategy_b"], as_index=False)
        .agg(
            comparisons=("outcome", "size"),
            strategy_a_wins=("outcome", lambda values: int((values == "A").sum())),
            strategy_b_wins=("outcome", lambda values: int((values == "B").sum())),
            ties=("outcome", lambda values: int((values == "TIE").sum())),
            participant_count=("participant_code", "nunique"),
        )
        .sort_values(["strategy_a", "strategy_b"])
        .reset_index(drop=True)
    )

    participant_count = int(data["participant_code"].nunique())
    summary = {
        "source_file_name": source.name,
        "consented_participant_count": participant_count,
        "comparison_count": int(len(preference_rows)),
        "task_count": int(data["task_id"].nunique()),
        "query_count": int(data["query_id"].nunique()),
        "valid_rating_count": int(rated.sum()),
        "missing_rating_count": missing_rating_count,
        "excluded_unconsented_row_count": excluded_unconsented_rows,
        "minimum_five_participant_target_met": participant_count >= 5,
        "statistical_significance_tested": False,
        "interpretation": (
            "Descriptive convenience-sample human feedback only. Do not claim population "
            "representativeness or statistical significance without a suitable study design."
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
    parser.add_argument("responses_csv", type=Path, help="Private, consented human-evaluation response CSV")
    parser.add_argument("--output-dir", type=Path, default=Path("reports/human_evaluation"))
    args = parser.parse_args()

    result = analyze_human_evaluation(args.responses_csv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "summary.json").write_text(
        json.dumps(result["summary"], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    for key in ("strategy_summary", "per_task_summary", "pairwise_summary"):
        result[key].to_csv(args.output_dir / f"{key}.csv", index=False)
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
    if not result["summary"]["minimum_five_participant_target_met"]:
        print("WARNING: Fewer than five consenting participants; treat the results as a pilot only.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
