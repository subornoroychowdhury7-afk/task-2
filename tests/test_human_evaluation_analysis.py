from __future__ import annotations

import pandas as pd
import pytest

from scripts.analyze_human_evaluation import _ndcg_at_5, analyze_human_evaluation
from scripts.prepare_human_evaluation import STRATEGY_PAIRS, prepare_study


def _response_rows(participant: str = "P001", query: str = "P001-S1") -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    ratings = {"A": [5, 4, 3, 2, 1], "B": [4, 3, 5, 2, 1]}
    for label in ("A", "B"):
        for rank in range(1, 6):
            rows.append(
                {
                    "participant_code": participant,
                    "consent_confirmed": "true",
                    "study_date": "2026-12-10",
                    "task_id": "S1",
                    "query_id": query,
                    "blind_list_label": label,
                    "restaurant_rank": str(rank),
                    "restaurant_id": str((100 if label == "A" else 200) + rank),
                    "relevance_rating_1_to_5": str(ratings[label][rank - 1]),
                    "list_preference_A_B_tie": "A" if label == "A" and rank == 1 else "",
                }
            )
    return rows


def _write_key(path, participant: str = "P001", query: str = "P001-S1") -> None:
    pd.DataFrame(
        [
            {
                "participant_code": participant,
                "task_id": "S1",
                "query_id": query,
                "strategy_pair": "sklearn|keras",
            }
        ]
    ).to_csv(path, index=False)


def test_analyzer_unblinds_from_private_key_and_calculates_metrics(tmp_path) -> None:
    response_path = tmp_path / "responses.csv"
    key_path = tmp_path / "study_key.csv"
    pd.DataFrame(_response_rows()).to_csv(response_path, index=False)
    _write_key(key_path)

    result = analyze_human_evaluation(
        response_path,
        study_key_path=key_path,
        n_boot=200,
    )

    summary = result["summary"]
    assert summary["consented_participant_count"] == 1
    assert summary["comparison_count"] == 1
    assert summary["complete_comparison_count"] == 1
    assert summary["valid_rating_count"] == 10
    assert summary["study_date_start"] == "2026-12-10"
    assert summary["study_date_end"] == "2026-12-10"
    assert summary["evidence_level"] == "small_convenience_sample_pilot_descriptive_only"

    strategy = result["strategy_summary"].set_index("strategy")
    assert strategy.loc["sklearn", "precision_at_5_mean"] == pytest.approx(0.4)
    assert strategy.loc["keras", "precision_at_5_mean"] == pytest.approx(0.4)
    assert strategy.loc["sklearn", "pooled_judgment_recall_at_5_mean"] == pytest.approx(0.5)
    assert strategy.loc["keras", "pooled_judgment_recall_at_5_mean"] == pytest.approx(0.5)
    assert 0 <= strategy.loc["sklearn", "ndcg_at_5_mean"] <= 1
    assert strategy.loc["sklearn", "relevance_mean_ci95"] == ""

    pair = result["pairwise_summary"].iloc[0]
    assert pair["strategy_a"] == "keras"
    assert pair["strategy_b"] == "sklearn"
    assert pair["strategy_a_wins"] == 0
    assert pair["strategy_b_wins"] == 1
    assert pair["ties"] == 0

    assert "participant_code" not in result["strategy_summary"].columns
    assert "participant_code" not in result["per_task_summary"].columns
    assert "participant_code" not in result["pairwise_summary"].columns


def test_analyzer_accepts_legacy_strategy_pair_column(tmp_path) -> None:
    path = tmp_path / "legacy_responses.csv"
    rows = _response_rows()
    for row in rows:
        row["strategy_pair"] = "sklearn|keras"
    pd.DataFrame(rows).to_csv(path, index=False)

    result = analyze_human_evaluation(path, n_boot=200)
    assert set(result["strategy_summary"]["strategy"]) == {"sklearn", "keras"}


def test_unconsented_rows_are_excluded_and_blank_consent_is_not_consent(tmp_path) -> None:
    path = tmp_path / "responses.csv"
    rows = _response_rows()
    for row in rows:
        row["strategy_pair"] = "sklearn|keras"
    declined_rows = _response_rows(participant="P002", query="P002-S1")
    for row in declined_rows:
        row["consent_confirmed"] = ""
        row["strategy_pair"] = "sklearn|keras"
    pd.DataFrame(rows + declined_rows).to_csv(path, index=False)

    result = analyze_human_evaluation(path, n_boot=200)
    assert result["summary"]["excluded_unconsented_row_count"] == 10
    assert result["summary"]["consented_participant_count"] == 1

    for row in rows:
        row["consent_confirmed"] = ""
    pd.DataFrame(rows).to_csv(path, index=False)
    with pytest.raises(ValueError, match="No rows have confirmed consent"):
        analyze_human_evaluation(path, n_boot=200)


def test_mixed_consent_status_within_participant_is_rejected(tmp_path) -> None:
    path = tmp_path / "responses.csv"
    rows = _response_rows()
    rows[0]["consent_confirmed"] = "false"
    for row in rows:
        row["strategy_pair"] = "sklearn|keras"
    pd.DataFrame(rows).to_csv(path, index=False)

    with pytest.raises(ValueError, match="Consent status must be consistent"):
        analyze_human_evaluation(path, n_boot=200)


def test_incomplete_relevance_ratings_are_reported_but_excluded_from_ranking_metrics(tmp_path) -> None:
    path = tmp_path / "responses.csv"
    rows = _response_rows()
    for row in rows:
        row["strategy_pair"] = "sklearn|keras"
    rows[0]["relevance_rating_1_to_5"] = ""
    pd.DataFrame(rows).to_csv(path, index=False)

    result = analyze_human_evaluation(path, n_boot=200)
    assert result["summary"]["missing_rating_count"] == 1
    assert result["summary"]["complete_comparison_count"] == 0
    assert result["summary"]["incomplete_comparison_count"] == 1
    assert result["strategy_summary"].empty
    pair = result["pairwise_summary"].iloc[0]
    assert pair["strategy_a"] == "keras"
    assert pair["strategy_b"] == "sklearn"
    assert pair["strategy_a_wins"] == 0
    assert pair["strategy_b_wins"] == 1


def test_duplicate_ranks_are_rejected(tmp_path) -> None:
    path = tmp_path / "responses.csv"
    rows = _response_rows()
    for row in rows:
        row["strategy_pair"] = "sklearn|keras"
    rows[1]["restaurant_rank"] = "1"
    pd.DataFrame(rows).to_csv(path, index=False)

    with pytest.raises(ValueError, match="Duplicate restaurant rank/list rows"):
        analyze_human_evaluation(path, n_boot=200)


def test_shared_restaurant_must_have_consistent_human_rating(tmp_path) -> None:
    path = tmp_path / "responses.csv"
    rows = _response_rows()
    for row in rows:
        row["strategy_pair"] = "sklearn|keras"
    rows[5]["restaurant_id"] = rows[0]["restaurant_id"]
    rows[5]["relevance_rating_1_to_5"] = "1"
    pd.DataFrame(rows).to_csv(path, index=False)

    with pytest.raises(ValueError, match="conflicting ratings across A/B"):
        analyze_human_evaluation(path, n_boot=200)


def test_private_key_must_cover_every_response_comparison(tmp_path) -> None:
    response_path = tmp_path / "responses.csv"
    key_path = tmp_path / "study_key.csv"
    pd.DataFrame(_response_rows()).to_csv(response_path, index=False)
    _write_key(key_path, participant="P999")

    with pytest.raises(ValueError, match="no matching private study-key entry"):
        analyze_human_evaluation(response_path, study_key_path=key_path, n_boot=200)


class _DummyRecommender:
    dataset_sha256 = "a" * 64

    @classmethod
    def load(cls, _artifact_dir):
        return cls()

    def recommend(self, _preferences, top_k: int, model: str):
        assert top_k == 5
        offset = {"popularity": 1000, "sklearn": 2000}.get(model, 3000)
        return pd.DataFrame(
            [
                {
                    "Restaurant ID": index + offset,
                    "Restaurant Name": f"Restaurant {index + 1}",
                    "City": "New Delhi",
                    "Country_Name": "India",
                    "Cuisines": "Italian, Pizza",
                    "Price range": 2,
                    "Cost_Source": "Observed",
                    "Cost_Imputed": 500.0 + index,
                    "Average Cost for two": 500.0 + index,
                    "Currency": "Indian Rupees(Rs.)",
                    "Has Table booking": "Yes",
                    "Has Online delivery": "Yes",
                }
                for index in range(5)
            ]
        )


def test_packet_generator_creates_blinded_balanced_packets(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        "scripts.prepare_human_evaluation.RestaurantRecommenderSystem",
        _DummyRecommender,
    )
    output = tmp_path / "study"
    summary = prepare_study(output_dir=output, artifacts_dir=tmp_path / "artifacts", participants=5, seed=17)

    assert summary["human_responses_generated"] is False
    assert summary["participant_packet_count"] == 5
    assert summary["scenario_count"] == 5
    packets = sorted((output / "participants").glob("*_packet.csv"))
    assert len(packets) == 5
    for packet_path in packets:
        packet = pd.read_csv(packet_path)
        assert len(packet) == 50
        assert set(packet["blind_list_label"]) == {"A", "B"}
        assert packet["query_id"].nunique() == 5
        assert "strategy_pair" not in packet.columns
        assert "model" not in packet.columns
        assert packet["relevance_rating_1_to_5"].isna().all()
        assert packet["list_preference_A_B_tie"].isna().all()

    key = pd.read_csv(output / "study_key.csv")
    assert len(key) == 25
    actual_pairs = {tuple(sorted(value.split("|"))) for value in key["strategy_pair"]}
    expected_pairs = {tuple(sorted(pair)) for pair in STRATEGY_PAIRS}
    assert actual_pairs == expected_pairs
    per_scenario_pair_counts = key.assign(
        unordered_pair=key["strategy_pair"].map(lambda value: "|".join(sorted(value.split("|"))))
    ).groupby(["task_id", "unordered_pair"]).size()
    assert (per_scenario_pair_counts == 1).all()


def test_packet_generator_refuses_to_overwrite_nonempty_directory(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(
        "scripts.prepare_human_evaluation.RestaurantRecommenderSystem",
        _DummyRecommender,
    )
    output = tmp_path / "study"
    output.mkdir()
    (output / "existing.txt").write_text("private", encoding="utf-8")

    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        prepare_study(output_dir=output, artifacts_dir=tmp_path / "artifacts", participants=5)


def test_ndcg_assigns_zero_gain_to_not_relevant_rating() -> None:
    assert pd.isna(_ndcg_at_5(pd.Series([1, 1, 1, 1, 1]).to_numpy(dtype=float)))
    assert _ndcg_at_5(pd.Series([5, 4, 3, 2, 1]).to_numpy(dtype=float)) == pytest.approx(1.0)


def test_randomized_blind_orientation_merges_into_one_canonical_pair(tmp_path) -> None:
    response_path = tmp_path / "responses.csv"
    key_path = tmp_path / "study_key.csv"
    first = _response_rows(participant="P001", query="P001-S1")
    second = _response_rows(participant="P002", query="P002-S1")
    # P001 sees sklearn as A and prefers A; P002 sees sklearn as B and prefers B.
    second = [
        {**row, "list_preference_A_B_tie": ("B" if row["blind_list_label"] == "A" and row["restaurant_rank"] == "1" else "")}
        for row in second
    ]
    pd.DataFrame(first + second).to_csv(response_path, index=False)
    pd.DataFrame(
        [
            {"participant_code": "P001", "task_id": "S1", "query_id": "P001-S1", "strategy_pair": "sklearn|keras"},
            {"participant_code": "P002", "task_id": "S1", "query_id": "P002-S1", "strategy_pair": "keras|sklearn"},
        ]
    ).to_csv(key_path, index=False)

    result = analyze_human_evaluation(response_path, study_key_path=key_path, n_boot=200)
    assert len(result["pairwise_summary"]) == 1
    pair = result["pairwise_summary"].iloc[0]
    assert pair["strategy_a"] == "keras"
    assert pair["strategy_b"] == "sklearn"
    assert pair["strategy_a_wins"] == 0
    assert pair["strategy_b_wins"] == 2
    assert pair["comparison_count"] == 2
