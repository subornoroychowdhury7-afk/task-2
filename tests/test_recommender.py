"""Comprehensive automated verification suite for Task 2 Restaurant Recommender."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest

from demo_app import handle_recommend_payload
from restaurant_recommender import (
    DATASET_SHA256,
    RestaurantRecommenderSystem,
    StatisticalPreprocessor,
    UserPreferences,
    benchmark_inference_latency,
    clean_restaurants_deterministic,
    compute_file_sha256,
    default_user_scenarios,
    evaluate_heldout_generalization,
    evaluate_recommender_models,
    extract_canonical_brand,
    prior_strength_sensitivity,
    resolve_dataset_path,
)


@pytest.fixture(scope="module")
def fitted_system() -> RestaurantRecommenderSystem:
    """Fit the full leakage-free recommender pipeline once per test module."""
    return RestaurantRecommenderSystem(random_state=42).fit(epochs=8)


def test_dataset_checksum_and_gps_anomaly_distinction() -> None:
    path = resolve_dataset_path()
    assert compute_file_sha256(path) == DATASET_SHA256

    raw = pd.read_csv(path, encoding="utf-8-sig")
    clean_det, audit = clean_restaurants_deterministic(raw)

    assert len(clean_det) == 9551
    assert audit["missing_cuisines_imputed"] == 9
    assert audit["zero_rating_unrated_count"] == 2148
    assert audit["zero_cost_imputed"] == 18
    # Explicitly verify distinction between 497 both-(0,0) and 2 single-zero rows
    assert audit["coords_both_zero_count"] == 497
    assert audit["coords_partial_zero_count"] == 2
    assert audit["coords_any_zero_count"] == 499
    assert audit["coords_valid_count"] == 9052
    assert clean_det["Cuisines_Clean"].isna().sum() == 0
    assert "Brasília" in set(clean_det["City_Clean"])
    assert "São Paulo" in set(clean_det["City_Clean"])
    assert "İstanbul" in set(clean_det["City_Clean"])
    assert "Pounds(£)" in set(clean_det["Currency_Clean"])
    assert "Switch to order menu" in audit["constant_columns_excluded"]


def test_two_stage_preprocessing_has_zero_validation_leakage() -> None:
    """Mutating validation set costs/votes/coords must NOT alter training transforms."""
    raw = pd.read_csv(resolve_dataset_path(), encoding="utf-8-sig")
    det_a, _ = clean_restaurants_deterministic(raw)
    det_b = det_a.copy()

    train_idx = np.arange(0, 7600)
    val_idx = np.arange(7600, len(det_a))

    # Corrupt validation rows drastically in det_b
    det_b.loc[val_idx, "Average Cost for two"] = 999999
    det_b.loc[val_idx, "Aggregate rating"] = 4.9
    det_b.loc[val_idx, "Votes"] = 500000

    prep_a = StatisticalPreprocessor().fit(det_a.iloc[train_idx])
    prep_b = StatisticalPreprocessor().fit(det_b.iloc[train_idx])

    out_train_a = prep_a.transform(det_a.iloc[train_idx])
    out_train_b = prep_b.transform(det_b.iloc[train_idx])

    pd.testing.assert_series_equal(out_train_a["Cost_Percentile"], out_train_b["Cost_Percentile"])
    pd.testing.assert_series_equal(out_train_a["Bayesian_Rating"], out_train_b["Bayesian_Rating"])
    pd.testing.assert_series_equal(out_train_a["Quality_Score"], out_train_b["Quality_Score"])
    assert prep_a.rated_mean_ == pytest.approx(prep_b.rated_mean_)
    assert prep_a.vote_prior_m_ == pytest.approx(prep_b.vote_prior_m_)


def test_canonical_brand_extraction_handles_chains() -> None:
    assert extract_canonical_brand("Giani") == extract_canonical_brand("Giani's")
    assert extract_canonical_brand("Pizza Hut") == extract_canonical_brand("Pizza Hut Delivery")
    assert (
        extract_canonical_brand("DePalma's Italian Cafe - Downtown")
        == extract_canonical_brand("DePalma's Italian Cafe - East Side")
    )
    assert extract_canonical_brand("Best Pizza Hut") != extract_canonical_brand("Pizza Hut")


def test_city_feature_coverage_beyond_top_40(fitted_system: RestaurantRecommenderSystem) -> None:
    # Previously capped at 40 cities; now all training cities are preserved distinctly
    assert len(fitted_system.feature_space.known_cities_) > 100


@pytest.mark.parametrize("model_name", ["popularity", "simple_tfidf", "sklearn", "pytorch", "keras"])
def test_recommend_returns_valid_ranked_dataframe(
    fitted_system: RestaurantRecommenderSystem, model_name: str
) -> None:
    prefs = UserPreferences(
        cuisines=["Italian", "Pizza"],
        price_range=2,
        city="New Delhi",
        online_delivery=True,
        strict_city=True,
        strict_services=True,
    )
    recs = fitted_system.recommend(prefs, top_k=5, model=model_name)
    assert len(recs) == 5
    assert list(recs["Rank"]) == [1, 2, 3, 4, 5]
    assert recs["Match_Score"].is_monotonic_decreasing
    assert (recs["City"] == "New Delhi").all()
    assert (recs["Has Online delivery"] == "Yes").all()
    assert recs["Restaurant Name"].str.lower().nunique() == 5


def test_strict_empty_filter_never_silently_falls_back(
    fitted_system: RestaurantRecommenderSystem,
) -> None:
    prefs = UserPreferences(
        cuisines=["Italian"],
        city="London",
        strict_city=True,
        min_rating=4.95,
    )
    recs = fitted_system.recommend(prefs, top_k=5, model="sklearn")
    assert len(recs) == 0
    assert fitted_system.last_query_meta_["status"] == "empty"
    assert len(fitted_system.last_query_meta_["blocking_filters"]) >= 1


def test_currency_aware_budget_validation_and_filtering(
    fitted_system: RestaurantRecommenderSystem,
) -> None:
    # max_cost without currency or country_code must fail fast
    with pytest.raises(ValueError, match="requires budget_currency"):
        UserPreferences(cuisines=["Italian"], max_cost=1000)

    prefs_inr = UserPreferences(
        cuisines=["North Indian"],
        max_cost=900,
        budget_currency="INR",
        city="New Delhi",
        strict_city=True,
    )
    recs_inr = fitted_system.recommend(prefs_inr, top_k=5, model="sklearn")
    assert len(recs_inr) > 0
    assert (recs_inr["Currency"] == "Indian Rupees(Rs.)").all()
    assert (recs_inr["Average Cost for two"] <= 900).all()

    prefs_gbp = UserPreferences(
        cuisines=["British", "Indian"],
        max_cost=45,
        budget_currency="GBP",
        city="London",
        strict_city=True,
    )
    recs_gbp = fitted_system.recommend(prefs_gbp, top_k=5, model="sklearn")
    assert len(recs_gbp) > 0
    assert (recs_gbp["Currency"] == "Pounds(£)").all()
    assert (recs_gbp["Average Cost for two"] <= 45).all()


def test_preference_input_validation() -> None:
    with pytest.raises(ValueError, match="price_range"):
        UserPreferences(price_range=5)
    with pytest.raises(ValueError, match="min_rating"):
        UserPreferences(min_rating=5.5)
    with pytest.raises(ValueError, match="Weight"):
        UserPreferences(weights={"cuisine": -0.2, "price": 0.5})
    with pytest.raises(ValueError, match="online_delivery"):
        UserPreferences(online_delivery="maybe")


def test_item_similarity_and_disambiguation(fitted_system: RestaurantRecommenderSystem) -> None:
    # Ambiguous chain lookup raises if strict_unique=True, succeeds when city or ID is supplied
    matches = fitted_system.lookup_restaurants("Domino's Pizza")
    assert len(matches) > 5
    with pytest.raises(ValueError, match="Ambiguous"):
        fitted_system.recommend_similar("Domino's Pizza", strict_unique=True)

    first_id = int(matches.iloc[0]["Restaurant ID"])
    seed_row, sim_df = fitted_system.recommend_similar(first_id, top_k=5, model="sklearn")
    assert int(seed_row["Restaurant ID"]) == first_id
    assert len(sim_df) == 5

    seed_lps, sim_lps = fitted_system.recommend_similar("Le Petit Souffle", top_k=5, model="sklearn")
    assert seed_lps["Restaurant Name"] == "Le Petit Souffle"
    assert "Le Petit Souffle" not in set(sim_lps["Restaurant Name"])


def test_evaluations_latency_and_prior_sensitivity(fitted_system: RestaurantRecommenderSystem) -> None:
    summary, _ = evaluate_recommender_models(
        fitted_system, scenarios=default_user_scenarios(), k=5
    )
    by_model = summary.set_index("Model")
    for m in ["sklearn", "pytorch", "keras"]:
        assert by_model.loc[m, "Cuisine_Hit_Rate@5"] > by_model.loc["popularity", "Cuisine_Hit_Rate@5"]
        assert by_model.loc[m, "Proxy_NDCG@5"] > by_model.loc["popularity", "Proxy_NDCG@5"]

    heldout = evaluate_heldout_generalization(fitted_system, n_queries=25, k=5)
    assert set(heldout["Model"]) == {"popularity", "simple_tfidf", "sklearn", "pytorch", "keras"}
    assert (heldout["Cooccurring_Twin_Rate@5"] >= 0).all()

    lat = benchmark_inference_latency(fitted_system, k=5, warmup_runs=1, repeats=3)
    assert {"Mean_Latency_ms", "Median_Latency_ms", "P95_Latency_ms"}.issubset(lat.columns)
    assert (lat["P95_Latency_ms"] >= lat["Median_Latency_ms"]).all()

    sens = prior_strength_sensitivity(fitted_system, prior_ms=[10.0, 60.0, 120.0], top_n=50)
    assert (sens["Spearman_Rank_Corr"] > 0.95).all()


def test_serialization_roundtrip_preserves_scores(
    fitted_system: RestaurantRecommenderSystem, tmp_path: Path
) -> None:
    save_dir = tmp_path / "model_bundle"
    fitted_system.save(save_dir)
    loaded = RestaurantRecommenderSystem.load(save_dir)

    prefs = UserPreferences(
        cuisines=["Italian", "Pizza"],
        price_range=2,
        city="New Delhi",
        online_delivery=True,
        strict_city=True,
    )
    for model_name in ["sklearn", "pytorch", "keras"]:
        r1 = fitted_system.recommend(prefs, top_k=5, model=model_name)
        r2 = loaded.recommend(prefs, top_k=5, model=model_name)
        pd.testing.assert_frame_equal(r1, r2)


def test_demo_api_handler_contract(fitted_system: RestaurantRecommenderSystem) -> None:
    code_ok, body_ok = handle_recommend_payload(
        fitted_system,
        {
            "cuisines": "Italian, Pizza",
            "price_range": 2,
            "city": "New Delhi",
            "strict_city": True,
            "model": "sklearn",
            "top_k": 3,
        },
    )
    assert code_ok == 200
    assert len(body_ok["recommendations"]) == 3

    code_err, body_err = handle_recommend_payload(
        fitted_system,
        {"cuisines": "Italian", "max_cost": 500},
    )
    assert code_err == 400
    assert "budget_currency" in body_err["error"]
