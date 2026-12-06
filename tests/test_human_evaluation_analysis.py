from __future__ import annotations

import pandas as pd
import pytest

from scripts.analyze_human_evaluation import analyze_human_evaluation


def _valid_responses() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "participant_code": "P001",
                "consent_confirmed": "true",
                "task_id": "T1",
                "query_id": "Q1",
                "strategy_pair": "sklearn|keras",
                "blind_list_label": "A",
                "restaurant_rank": "1",
                "restaurant_id": "100",
                "relevance_rating_1_to_5": "5",
                "list_preference_A_B_tie": "A",
            },
            {
                "participant_code": "P001",
                "consent_confirmed": "true",
                "task_id": "T1",
                "query_id": "Q1",
                "strategy_pair": "sklearn|keras",
                "blind_list_label": "A",
                "restaurant_rank": "2",
                "restaurant_id": "101",
                "relevance_rating_1_to_5": "4",
                "list_preference_A_B_tie": "",
            },
            {
                "participant_code": "P001",
                "consent_confirmed": "true",
                "task_id": "T1",
                "query_id": "Q1",
                "strategy_pair": "sklearn|keras",
                "blind_list_label": "B",
                "restaurant_rank": "1",
                "restaurant_id": "200",
                "relevance_rating_1_to_5": "3",
                "list_preference_A_B_tie": "",
            },
            {
                "participant_code": "P001",
                "consent_confirmed": "true",
                "task_id": "T1",
                "query_id": "Q1",
                "strategy_pair": "sklearn|keras",
                "blind_list_label": "B",
                "restaurant_rank": "2",
                "restaurant_id": "201",
                "relevance_rating_1_to_5": "4",
                "list_preference_A_B_tie": "",
            },
        ]
    )


def test_human_evaluation_analyzer_returns_aggregate_only_outputs(tmp_path) -> None:
    path = tmp_path / "responses.csv"
    _valid_responses().to_csv(path, index=False)

    result = analyze_human_evaluation(path)

    assert result["summary"]["consented_participant_count"] == 1
    assert result["summary"]["comparison_count"] == 1
    assert result["summary"]["valid_rating_count"] == 4
    assert result["summary"]["minimum_five_participant_target_met"] is False
    assert set(result["strategy_summary"]["strategy"]) == {"sklearn", "keras"}
    assert result["pairwise_summary"].iloc[0]["strategy_a_wins"] == 1
    assert "participant_code" not in result["strategy_summary"].columns


def test_human_evaluation_analyzer_excludes_unconsented_rows(tmp_path) -> None:
    path = tmp_path / "responses.csv"
    rows = _valid_responses()
    rows.loc[:, "consent_confirmed"] = "false"
    rows.to_csv(path, index=False)

    with pytest.raises(ValueError, match="No rows have confirmed consent"):
        analyze_human_evaluation(path)


def test_human_evaluation_analyzer_rejects_duplicate_ranks(tmp_path) -> None:
    path = tmp_path / "responses.csv"
    rows = _valid_responses()
    rows.loc[1, "restaurant_rank"] = "1"
    rows.to_csv(path, index=False)

    with pytest.raises(ValueError, match="Duplicate restaurant rank/list rows"):
        analyze_human_evaluation(path)
