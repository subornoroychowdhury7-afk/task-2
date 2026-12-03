"""Automated verification suite for Task 2 Restaurant Recommendation System."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pytest

from restaurant_recommender import (
    RestaurantRecommenderSystem,
    UserPreferences,
    default_user_scenarios,
    evaluate_recommender_models,
    preprocess_restaurants,
    resolve_dataset_path,
)


@pytest.fixture(scope="module")
def fitted_system() -> RestaurantRecommenderSystem:
    """Fit the full recommender pipeline once per test module."""
    return RestaurantRecommenderSystem(random_state=42).fit(epochs=8)


def test_dataset_preprocessing_invariants() -> None:
    path = resolve_dataset_path()
    raw = pd.read_csv(path, encoding="utf-8-sig")
    clean, audit = preprocess_restaurants(raw)

    assert len(clean) == 9551
    assert audit["missing_cuisines_imputed"] == 9
    assert audit["zero_rating_unrated_count"] == 2148
    assert audit["zero_cost_imputed"] == 18
    assert audit["zero_coords_imputed"] == 499
    assert clean["Cuisines_Clean"].isna().sum() == 0
    assert (clean["Cost_Imputed"] > 0).all()
    assert (clean["Latitude_Clean"] != 0).any()
    assert "Brasília" in set(clean["City_Clean"])
    assert "São Paulo" in set(clean["City_Clean"])
    assert "İstanbul" in set(clean["City_Clean"])
    assert "Pounds(£)" in set(clean["Currency_Clean"])
    assert "Switch to order menu" in audit["constant_columns_excluded"]


@pytest.mark.parametrize("model_name", ["popularity", "sklearn", "pytorch", "keras"])
def test_recommend_returns_valid_ranked_dataframe(
    fitted_system: RestaurantRecommenderSystem, model_name: str
) -> None:
    prefs = UserPreferences(
        cuisines=["Italian", "Pizza"],
        price_range=2,
        city="New Delhi",
        online_delivery=True,
        strict_city=True,
    )
    recs = fitted_system.recommend(prefs, top_k=5, model=model_name)
    assert len(recs) == 5
    assert list(recs["Rank"]) == [1, 2, 3, 4, 5]
    assert recs["Match_Score"].is_monotonic_decreasing
    assert (recs["City"] == "New Delhi").all()
    # Brand diversity check: no duplicate chain brands in top-5
    assert recs["Restaurant Name"].str.lower().nunique() == 5


def test_content_models_outperform_popularity_on_relevance(
    fitted_system: RestaurantRecommenderSystem,
) -> None:
    summary, _ = evaluate_recommender_models(
        fitted_system, scenarios=default_user_scenarios(), k=5
    )
    by_model = summary.set_index("Model")
    for m in ["sklearn", "pytorch", "keras"]:
        assert by_model.loc[m, "Cuisine_Hit@5"] > by_model.loc["popularity", "Cuisine_Hit@5"]
        assert by_model.loc[m, "NDCG@5"] > by_model.loc["popularity", "NDCG@5"]


def test_item_to_item_similarity_and_clustering(
    fitted_system: RestaurantRecommenderSystem,
) -> None:
    seed_row, sim_df = fitted_system.recommend_similar(
        "Le Petit Souffle", top_k=5, model="sklearn"
    )
    assert seed_row["Restaurant Name"] == "Le Petit Souffle"
    assert len(sim_df) == 5
    assert "Le Petit Souffle" not in set(sim_df["Restaurant Name"])
    assert "Cluster" in fitted_system.df.columns
    assert fitted_system.df["Cluster"].nunique() >= 3


def test_graceful_handling_of_rare_or_unconstrained_query(
    fitted_system: RestaurantRecommenderSystem,
) -> None:
    prefs = UserPreferences(cuisines=["Filipino"], price_range=3)
    recs = fitted_system.recommend(prefs, top_k=5, model="sklearn")
    assert len(recs) == 5
    assert recs["Cuisines"].str.contains("Filipino", case=False).any()
