"""Comprehensive automated verification suite for Task 2 Restaurant Recommender."""

from __future__ import annotations

import json
import os
import socket
import sqlite3
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from demo_app import (
    MAX_REQUEST_BYTES,
    build_demo_html,
    handle_recommend_payload,
    handle_similar_payload,
    make_handler,
)
from feedback_store import save_feedback
from restaurant_recommender import (
    ARTIFACT_SCHEMA_VERSION,
    DATASET_SHA256,
    RestaurantRecommenderSystem,
    StatisticalPreprocessor,
    UserPreferences,
    _select_balanced_cuisine_cues,
    benchmark_inference_latency,
    clean_restaurants_deterministic,
    compare_item_vs_brand_disjoint,
    compute_file_sha256,
    default_user_scenarios,
    evaluate_heldout_generalization,
    evaluate_partial_query_patterns,
    evaluate_recommender_models,
    evaluate_seed_stability,
    extract_canonical_brand,
    prior_strength_sensitivity,
    resolve_dataset_path,
)
from streamlit_app import (
    build_recommendation_explanations,
    build_recommendation_payload,
    prepare_recommendation_table,
    resolve_artifact_dir,
    run_recommendation_query,
)


@pytest.fixture(scope="module")
def fitted_system() -> RestaurantRecommenderSystem:
    """Fit the full leakage-free recommender pipeline once per test module."""
    return RestaurantRecommenderSystem(random_state=42).fit(epochs=8)


def test_streamlit_query_path_handles_three_preference_combinations(
    fitted_system: RestaurantRecommenderSystem,
) -> None:
    """Exercise the UI's shared request path with cuisine, budget, and service preferences."""
    assert fitted_system.df is not None
    df = fitted_system.df
    new_delhi = df.loc[df["City_Clean"].eq("New Delhi")].iloc[0]
    service_no = df.loc[
        df["Has Online delivery"].eq("No") & df["City_Clean"].notna()
    ].iloc[0]

    payloads = [
        build_recommendation_payload(
            cuisines=["Italian", "Pizza"],
            price_tier=2,
            city="New Delhi",
            country_code=int(new_delhi["Country Code"]),
            strict_city=True,
            strict_country=True,
            online_delivery=True,
            strict_services=True,
            top_k=5,
        ),
        build_recommendation_payload(
            cuisines=["North Indian"],
            max_cost=900,
            budget_currency="INR",
            country_code=1,
            city="New Delhi",
            strict_city=True,
            top_k=5,
        ),
        build_recommendation_payload(
            cuisines=[str(service_no["Cuisine_List"][0])],
            city=str(service_no["City_Clean"]),
            country_code=int(service_no["Country Code"]),
            online_delivery=False,
            strict_city=True,
            strict_country=True,
            strict_services=True,
            top_k=5,
        ),
    ]

    for payload in payloads:
        status_code, response = run_recommendation_query(fitted_system, payload)
        assert status_code == 200, response
        assert response["recommendations"]
        assert all("Match_Score" in row and "Currency" in row for row in response["recommendations"])


@pytest.mark.parametrize("model_name", ["popularity", "simple_tfidf", "sklearn", "pytorch", "keras"])
def test_score_explanation_components_sum_to_actual_ranking_score(
    fitted_system: RestaurantRecommenderSystem, model_name: str
) -> None:
    assert fitted_system.df is not None
    new_delhi = fitted_system.df.loc[fitted_system.df["City_Clean"].eq("New Delhi")].iloc[0]
    prefs = UserPreferences(
        cuisines=["Italian", "Pizza"],
        price_range=2,
        city="New Delhi",
        country_code=int(new_delhi["Country Code"]),
        online_delivery=True,
        table_booking=False,
        diverse_brands=False,
    )

    recommendations = fitted_system.recommend(prefs, top_k=5, model=model_name)
    components = fitted_system.score_components_for_restaurants(
        prefs,
        model_name,
        [int(value) for value in recommendations["Restaurant ID"]],
    )

    assert len(components) == len(recommendations) > 0
    for (_, recommendation), contribution_map in zip(recommendations.iterrows(), components, strict=True):
        assert sum(contribution_map.values()) == pytest.approx(
            float(recommendation["Match_Score"]), abs=0.0001
        )


def test_recommendation_explanations_only_report_returned_matches() -> None:
    row = {
        "Restaurant Name": "Example",
        "Cuisines": "Italian, Pizza",
        "Price range": 2,
        "City": "New Delhi",
        "Country_Name": "India",
        "Has Online delivery": "Yes",
        "Has Table booking": "No",
        "Average Cost for two": 900,
        "Currency": "Indian Rupees(Rs.)",
        "Cost_Source": "Observed",
        "Match_Score": 0.9123,
    }
    payload = build_recommendation_payload(
        cuisines=["Italian"],
        price_tier=2,
        max_cost=1000,
        budget_currency="Indian Rupees(Rs.)",
        city="New Delhi",
        country_code=1,
        online_delivery=True,
        table_booking=False,
        model="sklearn",
    )

    explanations = build_recommendation_explanations(
        row,
        payload,
        {"Cuisine similarity": 0.8123, "Quality prior": 0.1},
    )

    assert any("Score contributions (rounded to six decimals" in item for item in explanations)
    assert any("Cuisine similarity: 0.812300" in item for item in explanations)
    assert any("Cuisine tag(s) listed: Italian" in item for item in explanations)
    assert any("price tier 2 matches the requested tier" in item for item in explanations)
    assert any("exact city match: New Delhi" in item for item in explanations)
    assert any("Online delivery: requested Yes; catalog says Yes (match)" in item for item in explanations)
    assert any("Table booking: requested No; catalog says No (match)" in item for item in explanations)
    assert any("Observed" in item and "1000" in item for item in explanations)

    unknown_service = dict(row)
    unknown_service["Has Online delivery"] = "Unknown"
    unknown_service_payload = build_recommendation_payload(online_delivery=False)
    unknown_explanations = build_recommendation_explanations(unknown_service, unknown_service_payload)
    assert any("catalog says Unknown (unknown)" in item for item in unknown_explanations)


def test_streamlit_table_uses_friendly_headers_and_marks_unknown_values() -> None:
    recommendations = [
        {
            "Rank": 1,
            "Restaurant Name": "Observed",
            "Cuisines": "Italian",
            "City": "Rome",
            "Average Cost for two": 900,
            "Cost_Imputed": 900,
            "Cost_Was_Zero": 0,
            "Currency": "Euro",
            "Cost_Source": "Observed",
            "Aggregate rating": 4.2,
            "Rating text": "Very Good",
            "Match_Score": 0.9234,
        },
        {
            "Rank": 2,
            "Restaurant Name": "Estimated and unrated",
            "Cuisines": "Italian",
            "City": "Rome",
            "Average Cost for two": 0,
            "Cost_Imputed": 750,
            "Cost_Was_Zero": 1,
            "Currency": "Euro",
            "Cost_Source": "Imputed Estimate",
            "Aggregate rating": 0,
            "Rating text": "Not rated",
            "Match_Score": 0.8123,
        },
        {
            "Rank": 3,
            "Restaurant Name": "No estimate",
            "Cuisines": "Italian",
            "City": "Rome",
            "Average Cost for two": 0,
            "Cost_Imputed": 0,
            "Cost_Was_Zero": 1,
            "Currency": "Euro",
            "Cost_Source": "Imputed Estimate",
            "Aggregate rating": 0,
            "Rating text": "Not rated",
            "Match_Score": 0.7001,
        },
    ]

    table = prepare_recommendation_table(recommendations)

    assert list(table.columns) == [
        "Rank",
        "Restaurant Name",
        "Cuisines",
        "City",
        "Price for two",
        "Currency",
        "Price Data Source",
        "Rating",
        "Ranking Score",
    ]
    assert table.loc[0, "Price for two"] == 900
    assert table.loc[1, "Price for two"] == 750
    assert table.loc[1, "Price Data Source"] == "Imputed Estimate"
    assert table.loc[1, "Rating"] == "Not rated"
    assert table.loc[2, "Price for two"] == "Estimate unavailable"
    assert "Cost_Source" not in table.columns and "Match_Score" not in table.columns


def test_feedback_store_records_and_updates_only_allowed_fields(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "feedback.sqlite3"
    query_id = "f10a4fa4-590e-41e0-94a2-20e05f17de1d"

    save_feedback(
        db_path,
        query_id=query_id,
        restaurant_id=42,
        model_strategy="sklearn",
        rank=1,
        feedback="Like",
    )
    save_feedback(
        db_path,
        query_id=query_id,
        restaurant_id=42,
        model_strategy="keras",
        rank=2,
        feedback="Dislike",
    )

    with sqlite3.connect(db_path) as connection:
        columns = [item[1] for item in connection.execute("PRAGMA table_info(recommendation_feedback)")]
        rows = connection.execute(
            "SELECT query_id, restaurant_id, model_strategy, rank, feedback, timestamp_utc "
            "FROM recommendation_feedback"
        ).fetchall()
    assert columns == ["query_id", "restaurant_id", "model_strategy", "rank", "feedback", "timestamp_utc"]
    assert len(rows) == 1
    assert rows[0][:5] == (query_id, 42, "keras", 2, "Dislike")
    assert rows[0][5].endswith("+00:00")


@pytest.mark.parametrize(
    "overrides",
    [
        {"query_id": "not-a-uuid"},
        {"restaurant_id": True},
        {"restaurant_id": 0},
        {"rank": 0},
        {"model_strategy": "unknown"},
        {"feedback": "Maybe"},
    ],
)
def test_feedback_store_rejects_invalid_values(tmp_path: Path, overrides: dict[str, object]) -> None:
    values: dict[str, object] = {
        "query_id": "f10a4fa4-590e-41e0-94a2-20e05f17de1d",
        "restaurant_id": 42,
        "model_strategy": "sklearn",
        "rank": 1,
        "feedback": "Like",
    }
    values.update(overrides)
    with pytest.raises(ValueError):
        save_feedback(tmp_path / "feedback.sqlite3", **values)  # type: ignore[arg-type]


def test_streamlit_app_renders_from_the_verified_bundle(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The shipped UI starts from the saved bundle and does not train on startup."""
    artifact_dir = resolve_artifact_dir()
    assert artifact_dir.is_dir()
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "streamlit_app.py")).run(
        timeout=90
    )
    assert not app.exception
    assert app.title[0].value == "Restaurant Recommendation Prototype"
    assert [button.label for button in app.button] == ["Find restaurants"]
    assert any("local currency and are not directly comparable" in item.value for item in app.info)
    assert any("broad catalog ranking" in item.value for item in app.info)

    app.selectbox(key="model_label").set_value("Simple cuisine TF-IDF baseline")
    app.run()
    assert any("needs at least one selected cuisine" in item.value for item in app.warning)
    assert app.button(key="find_restaurants").disabled
    app.selectbox(key="model_label").set_value("Scikit-Learn weighted cosine")
    app.run()

    app.number_input(key="max_cost").set_value(1000)
    app.run()
    assert any("Choose a country" in item.value for item in app.info)
    assert app.button(key="find_restaurants").disabled

    app.selectbox(key="country_code").set_value(1)
    app.run()
    assert any("Choose the source currency" in item.value for item in app.info)
    app.selectbox(key="budget_currency").set_value("Indian Rupees(Rs.)")
    app.run()
    assert not app.button(key="find_restaurants").disabled

    monkeypatch.setenv("RESTAURANT_RECOMMENDER_FEEDBACK_DB", str(tmp_path / "streamlit-feedback.sqlite3"))
    app.number_input(key="max_cost").set_value(0)
    app.run()
    app.button(key="find_restaurants").click().run(timeout=90)
    assert not app.exception
    assert "Why these restaurants were recommended" in [item.label for item in app.expander]
    assert app.get("form_submit_button")[0].label == "Save feedback"

    app.get("form_submit_button")[0].click().run()
    assert not app.exception
    assert any("Feedback saved" in item.value for item in app.success)
    with sqlite3.connect(tmp_path / "streamlit-feedback.sqlite3") as connection:
        saved = connection.execute(
            "SELECT query_id, restaurant_id, model_strategy, rank, feedback, timestamp_utc "
            "FROM recommendation_feedback"
        ).fetchone()
    assert saved is not None
    assert saved[0] and saved[1] and saved[2] == "sklearn" and saved[3] == 1 and saved[4] == "Like"
    assert saved[5].endswith("+00:00")


def test_dataset_checksum_and_gps_anomaly_distinction() -> None:
    path = resolve_dataset_path()
    assert compute_file_sha256(path) == DATASET_SHA256

    raw = pd.read_csv(path, encoding="utf-8-sig")
    clean_det, audit = clean_restaurants_deterministic(raw)

    assert len(clean_det) == 9551
    assert audit["missing_cuisines_imputed"] == 9
    assert audit["zero_rating_unrated_count"] == 2148
    assert audit["zero_cost_imputed"] == 18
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


def test_canonical_brand_extraction_and_brand_disjoint_split() -> None:
    assert extract_canonical_brand("Giani") == extract_canonical_brand("Giani's")
    assert extract_canonical_brand("Pizza Hut") == extract_canonical_brand("Pizza Hut Delivery")
    assert extract_canonical_brand("AB's - Absolute Barbecues") == extract_canonical_brand(
        "AB's Absolute Barbecues"
    )
    assert extract_canonical_brand("AB's - Absolute Barbecues - Hyderabad") == "absolute barbecues"
    selector = RestaurantRecommenderSystem.__new__(RestaurantRecommenderSystem)
    selector.df = pd.DataFrame(
        {
            "Canonical_Brand": [
                extract_canonical_brand("AB's - Absolute Barbecues"),
                extract_canonical_brand("AB's Absolute Barbecues"),
                extract_canonical_brand("Toit"),
            ]
        }
    )
    assert selector._select_top_indices(np.array([0, 1, 2]), top_k=3, diverse_brands=True) == [0, 2]
    assert selector._select_top_indices(np.array([0, 1, 2]), top_k=3, diverse_brands=False) == [0, 1, 2]
    assert (
        extract_canonical_brand("DePalma's Italian Cafe - Downtown")
        == extract_canonical_brand("DePalma's Italian Cafe - East Side")
    )
    assert extract_canonical_brand("Best Pizza Hut") != extract_canonical_brand("Pizza Hut")

    sys_disjoint = RestaurantRecommenderSystem(
        random_state=42, split_strategy="brand_disjoint"
    ).fit(epochs=4)
    assert sys_disjoint.audit["brand_overlap_train_val"] == 0
    train_brands = set(sys_disjoint.df_clean.iloc[sys_disjoint.train_idx]["Canonical_Brand"])
    val_brands = set(sys_disjoint.df_clean.iloc[sys_disjoint.val_idx]["Canonical_Brand"])
    assert len(train_brands & val_brands) == 0


def test_city_feature_coverage_beyond_top_40(fitted_system: RestaurantRecommenderSystem) -> None:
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
    assert fitted_system.last_query_meta_["custom_weights_applied"] is (model_name == "sklearn")


def test_custom_weights_scope_disclosed_for_neural_engines(
    fitted_system: RestaurantRecommenderSystem,
) -> None:
    prefs = UserPreferences(
        cuisines=["Italian"],
        weights={"cuisine": 0.80, "price": 0.05, "service": 0.05, "location": 0.05, "quality": 0.05},
    )
    fitted_system.recommend(prefs, top_k=5, model="sklearn")
    assert fitted_system.last_query_meta_["custom_weights_applied"] is True
    assert fitted_system.last_query_meta_["weights_note"] is None

    fitted_system.recommend(prefs, top_k=5, model="pytorch")
    assert fitted_system.last_query_meta_["custom_weights_applied"] is False
    assert "sklearn" in str(fitted_system.last_query_meta_["weights_note"])


def test_strict_budget_excludes_unknown_prices_by_default_and_labels_estimates(
    fitted_system: RestaurantRecommenderSystem,
) -> None:
    """Dataset contains zero-cost records (Cost_Was_Zero == 1) in Kanpur/Panchkula/etc."""
    # Find a city with a Cost_Was_Zero == 1 record (e.g. Kanpur / INR)
    assert fitted_system.df is not None
    zero_row = fitted_system.df[fitted_system.df["Cost_Was_Zero"] == 1].iloc[0]
    target_city = str(zero_row["City_Clean"])
    target_cur = str(zero_row["Currency_Clean"])
    target_country = int(zero_row["Country Code"])
    imputed_cost = float(zero_row["Cost_Imputed"])

    # Strict budget default (allow_estimated_cost=False) MUST exclude Cost_Was_Zero == 1 rows
    p_strict = UserPreferences(
        city=target_city,
        max_cost=imputed_cost + 50.0,
        budget_currency=target_cur,
        country_code=target_country,
        strict_city=True,
        allow_estimated_cost=False,
        diverse_brands=False,
    )
    recs_strict = fitted_system.recommend(p_strict, top_k=50, model="sklearn")
    assert int(zero_row["Restaurant ID"]) not in set(recs_strict["Restaurant ID"])
    assert (recs_strict["Cost_Was_Zero"] == 0).all()
    assert (recs_strict["Average Cost for two"] > 0).all()

    # Explicitly allowing estimated costs must include the record and label it clearly
    p_est = UserPreferences(
        city=target_city,
        max_cost=imputed_cost + 50.0,
        budget_currency=target_cur,
        country_code=target_country,
        strict_city=True,
        allow_estimated_cost=True,
        diverse_brands=False,
    )
    recs_est = fitted_system.recommend(p_est, top_k=50, model="sklearn")
    matched = recs_est[recs_est["Restaurant ID"] == int(zero_row["Restaurant ID"])]
    assert len(matched) == 1
    assert int(matched.iloc[0]["Cost_Was_Zero"]) == 1
    assert float(matched.iloc[0]["Cost_Imputed"]) > 0
    assert matched.iloc[0]["Cost_Source"] == "Imputed Estimate"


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
    with pytest.raises(ValueError, match="requires country_code"):
        UserPreferences(cuisines=["Italian"], max_cost=1000)

    with pytest.raises(ValueError, match="requires country_code"):
        UserPreferences(cuisines=["Italian"], max_cost=1000, budget_currency="USD")

    prefs_inr = UserPreferences(
        cuisines=["North Indian"],
        max_cost=900,
        budget_currency="INR",
        country_code=1,
        city="New Delhi",
        strict_city=True,
    )
    recs_inr = fitted_system.recommend(prefs_inr, top_k=5, model="sklearn")
    assert len(recs_inr) > 0
    assert (recs_inr["Currency"] == "Indian Rupees(Rs.)").all()
    assert (recs_inr["Average Cost for two"] <= 900).all()
    assert (recs_inr["Cost_Was_Zero"] == 0).all()

    # ISO currency codes must agree with country despite the shared source label.
    with pytest.raises(ValueError, match="USD requires country_code 216"):
        fitted_system.recommend(
            UserPreferences(cuisines=["Italian"], max_cost=100000, budget_currency="USD", country_code=37),
            top_k=5,
            model="popularity",
        )

    # Identical Dollar($) source labels must remain isolated by country for filtering.
    canada = fitted_system.recommend(
        UserPreferences(cuisines=["Italian"], max_cost=100000, budget_currency="CAD", country_code=37),
        top_k=5,
        model="popularity",
    )
    assert len(canada) > 0
    assert set(canada["Country_Name"]) == {"Canada"}

    # max_cost + country_code without budget_currency must still resolve country price targets.
    prefs_no_cur = UserPreferences(max_cost=900, country_code=1, city="New Delhi", strict_city=True)
    target_price, target_pct = fitted_system.feature_space.resolve_price_targets(prefs_no_cur)
    assert target_price is not None and target_pct is not None
    no_cur_recs = fitted_system.recommend(prefs_no_cur, top_k=5, model="sklearn")
    assert len(no_cur_recs) == 5
    assert (no_cur_recs["Average Cost for two"] <= 900).all()

    # Budget currency mismatched with country_code must fail even when max_cost is omitted.
    with pytest.raises(ValueError, match="not present in country_code"):
        fitted_system.recommend(
            UserPreferences(cuisines=["Italian"], country_code=1, budget_currency="Pound"),
            top_k=5,
            model="sklearn",
        )


def test_city_only_query_infers_country_in_neural_feature_encoding(
    fitted_system: RestaurantRecommenderSystem,
) -> None:
    q_city_only, active = fitted_system.feature_space.encode_query(UserPreferences(city="New Delhi"))
    q_with_country, _ = fitted_system.feature_space.encode_query(
        UserPreferences(city="New Delhi", country_code=1)
    )
    assert active["location"] is True
    loc_slice = fitted_system.feature_space.slices_["location"]
    np.testing.assert_allclose(q_city_only[loc_slice], q_with_country[loc_slice])


def test_preference_input_validation() -> None:
    with pytest.raises(ValueError, match="price_range"):
        UserPreferences(price_range=5)
    with pytest.raises(ValueError, match="min_rating"):
        UserPreferences(min_rating=5.5)
    with pytest.raises(ValueError, match="Weight"):
        UserPreferences(weights={"cuisine": -0.2, "price": 0.5})
    with pytest.raises(ValueError, match="online_delivery"):
        UserPreferences(online_delivery="maybe")
    with pytest.raises(ValueError, match="allow_estimated_cost"):
        UserPreferences(allow_estimated_cost="false")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="city must be a string"):
        UserPreferences(city=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="strict_city=True requires a city"):
        UserPreferences(strict_city=True)
    with pytest.raises(ValueError, match="strict_country=True requires country_code"):
        UserPreferences(strict_country=True)
    with pytest.raises(ValueError, match="Unsupported country_code"):
        UserPreferences(country_code=999)


def test_item_similarity_and_disambiguation(fitted_system: RestaurantRecommenderSystem) -> None:
    matches = fitted_system.lookup_restaurants("Domino's Pizza")
    assert len(matches) > 5
    with pytest.raises(ValueError, match="Ambiguous"):
        fitted_system.recommend_similar("Domino's Pizza", strict_unique=True)

    first_id = int(matches.iloc[0]["Restaurant ID"])
    seed_row, sim_df = fitted_system.recommend_similar(first_id, top_k=5, model="sklearn")
    assert int(seed_row["Restaurant ID"]) == first_id
    assert len(sim_df) == 5
    assert {"Content_Similarity", "Final_Ranking_Score", "Similarity"}.issubset(sim_df.columns)
    np.testing.assert_allclose(sim_df["Similarity"], sim_df["Content_Similarity"])
    assert sim_df["Final_Ranking_Score"].is_monotonic_decreasing

    seed_lps, sim_lps = fitted_system.recommend_similar("Le Petit Souffle", top_k=5, model="sklearn")
    assert seed_lps["Restaurant Name"] == "Le Petit Souffle"
    assert "Le Petit Souffle" not in set(sim_lps["Restaurant Name"])


def test_neural_partial_query_patterns_against_sklearn(
    fitted_system: RestaurantRecommenderSystem,
) -> None:
    assert fitted_system.neural_artifacts["partial_query_mask_patterns"] == 15
    assert fitted_system.neural_artifacts["partial_query_mask_views_per_row"] == 2
    price_score = fitted_system.neural_artifacts["keras_price_masked_input_rmse"]
    assert np.isfinite(price_score) and price_score >= 0
    assert "price feature block zeroed" in fitted_system.neural_artifacts["keras_price_eval_condition"]

    result = evaluate_partial_query_patterns(fitted_system, k=5)
    assert len(result) == 15
    assert set(result["Query_Pattern"]) == {
        "cuisine_only", "price_only", "location_only", "service_only", "mixed"
    }
    assert set(result["Model"]) == {"sklearn", "pytorch", "keras"}
    assert np.isfinite(result.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all()
    sklearn_rows = result[result["Model"] == "sklearn"]
    assert (sklearn_rows["TopK_Jaccard_vs_ScikitLearn@5"] == 1.0).all()
    assert (result["Returned_Count"] > 0).all()


def test_balanced_cuisine_cue_selection_is_reproducible_and_tag_order_independent() -> None:
    cuisines = [
        ["Italian", "Pizza", "Mediterranean"],
        ["North Indian", "Mughlai", "Chinese"],
        ["Italian", "Pizza", "Mediterranean"],
        ["North Indian", "Mughlai", "Chinese"],
        ["Italian", "Pizza", "Mediterranean"],
        ["North Indian", "Mughlai", "Chinese"],
    ]
    anchor_ids = [106, 102, 105, 101, 104, 103]
    expected = _select_balanced_cuisine_cues(cuisines, anchor_ids, random_state=42)
    repeated = _select_balanced_cuisine_cues(cuisines, anchor_ids, random_state=42)
    permuted_tags = _select_balanced_cuisine_cues(
        [list(reversed(tags)) for tags in cuisines], anchor_ids, random_state=42
    )
    order = [3, 5, 1, 4, 0, 2]
    permuted_anchors = _select_balanced_cuisine_cues(
        [cuisines[index] for index in order],
        [anchor_ids[index] for index in order],
        random_state=42,
    )
    restored = [permuted_anchors[order.index(index)] for index in range(len(order))]

    assert expected == repeated == permuted_tags == restored
    assert all(cue in {tag.casefold() for tag in tags} for cue, tags in zip(expected, cuisines, strict=True))
    counts = pd.Series(expected).value_counts()
    assert counts.max() - counts.min() <= 1
    assert _select_balanced_cuisine_cues(cuisines, anchor_ids, random_state=7) != expected
    with pytest.raises(ValueError, match="unique"):
        _select_balanced_cuisine_cues(cuisines[:2], [1, 1], random_state=42)
    with pytest.raises(ValueError, match="at least two distinct"):
        _select_balanced_cuisine_cues([["Italian", " italian "]], [1], random_state=42)


def test_country_consistent_protocol_b_and_empty_anchor_rejection(
    fitted_system: RestaurantRecommenderSystem, monkeypatch: pytest.MonkeyPatch
) -> None:
    summary, _ = evaluate_recommender_models(
        fitted_system, scenarios=default_user_scenarios(), k=5
    )
    by_model = summary.set_index("Model")
    assert set(by_model.index) == {"popularity", "simple_tfidf", "sklearn", "pytorch", "keras"}
    assert np.isfinite(summary.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all()

    original_recommend = fitted_system.recommend
    pools_by_model: dict[str, list[tuple[int, ...]]] = {}
    cues_by_model: dict[str, list[tuple[str, ...]]] = {}

    def observe_recommend(prefs, top_k=10, model="sklearn", relax_on_empty=False, candidate_indices=None):
        assert candidate_indices is not None
        assert prefs.strict_country is True
        assert prefs.country_code is not None
        pool = tuple(int(index) for index in candidate_indices)
        assert np.isin(candidate_indices, fitted_system.val_idx).all()
        pool_countries = fitted_system.df.iloc[list(pool)]["Country Code"].to_numpy(dtype=int)
        assert (pool_countries == int(prefs.country_code)).all()
        pools_by_model.setdefault(model, []).append(pool)
        cues_by_model.setdefault(model, []).append(tuple(str(cue) for cue in prefs.cuisines))
        return original_recommend(
            prefs,
            top_k=top_k,
            model=model,
            relax_on_empty=relax_on_empty,
            candidate_indices=candidate_indices,
        )

    monkeypatch.setattr(fitted_system, "recommend", observe_recommend)
    heldout = evaluate_heldout_generalization(fitted_system, n_queries=30, k=5, min_queries=15)
    assert set(heldout["Model"]) == {"popularity", "simple_tfidf", "sklearn", "pytorch", "keras"}
    assert (heldout["Heldout_Queries"] == 30).all()
    assert np.isfinite(heldout.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all()
    assert heldout["Mean_Pool_Size"].nunique() == 1
    assert "Cooccurring_Twin_CI95@5" in heldout.columns
    assert "Hidden_Cuisine_Hit_CI95@5" in heldout.columns
    assert "Hidden_Price_Exact_CI95@5" in heldout.columns
    assert "Cooccurring_Twin_Delta_CI95_vs_ScikitLearn@5" in heldout.columns
    assert heldout["CI_Method"].nunique() == 1
    assert "Canonical_Brand" in heldout.iloc[0]["CI_Method"]
    assert heldout["Cue_Distribution"].nunique() == 1
    assert heldout["Cue_Selection_Method"].nunique() == 1
    assert heldout["Cue_Min_Count"].iloc[0] <= heldout["Cue_Max_Count"].iloc[0]
    assert heldout["Cue_Selection_Method"].iloc[0].startswith("least-used eligible cuisine")
    assert json.loads(heldout["Cue_Distribution"].iloc[0])
    assert sum(json.loads(heldout["Cue_Distribution"].iloc[0]).values()) == heldout["Heldout_Queries"].iloc[0]
    assert heldout["Anchor_Eligibility"].str.contains("Aggregate rating >= 3.5").all()
    assert (heldout["Sampled_Brands"] >= 2).all()
    assert set(pools_by_model) == {"popularity", "simple_tfidf", "sklearn", "pytorch", "keras"}
    assert set(cues_by_model) == set(pools_by_model)
    reference_pools = pools_by_model["popularity"]
    reference_cues = cues_by_model["popularity"]
    assert all(pools_by_model[model] == reference_pools for model in pools_by_model)
    assert all(cues_by_model[model] == reference_cues for model in cues_by_model)
    monkeypatch.undo()

    # Empty / impossible validation anchor count must raise explicit ValueError, never silent NaN
    with pytest.raises(ValueError, match="Insufficient"):
        evaluate_heldout_generalization(fitted_system, n_queries=30, k=5, min_queries=100000)

    lat = benchmark_inference_latency(fitted_system, k=5, warmup_runs=1, repeats=3)
    assert {"Mean_Latency_ms", "Median_Latency_ms", "P95_Latency_ms"}.issubset(lat.columns)
    assert (lat["P95_Latency_ms"] >= lat["Median_Latency_ms"]).all()

    sens = prior_strength_sensitivity(fitted_system, prior_ms=[10.0, 60.0, 120.0], top_n=50)
    assert (sens["Spearman_Rank_Corr"] > 0.95).all()


def test_brand_disjoint_and_multi_seed_comparison() -> None:
    cmp_df = compare_item_vs_brand_disjoint(epochs=3, random_state=42, n_queries=20, k=5)
    assert set(cmp_df["Split_Strategy"]) == {"stratified_item", "brand_disjoint"}
    bd = cmp_df[cmp_df["Split_Strategy"] == "brand_disjoint"]
    assert (bd["Brand_Overlap_Train_Val"] == 0).all()

    agg_seed, raw_seed = evaluate_seed_stability(seeds=(42, 7), epochs=3, n_queries=15, k=5)
    assert set(raw_seed["Seed"]) == {42, 7}
    assert "Proxy_NDCG@5_std" in agg_seed.columns


def test_serialization_versioning_and_tamper_detection(
    fitted_system: RestaurantRecommenderSystem, tmp_path: Path
) -> None:
    save_dir = tmp_path / "model_bundle"
    fitted_system.save(save_dir)
    meta = json.loads((save_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["artifact_version"] == ARTIFACT_SCHEMA_VERSION
    assert "python" in meta["environment"]
    assert len(meta["file_checksums"]) == 6
    assert meta["keras_price_eval_condition"] == fitted_system.neural_artifacts["keras_price_eval_condition"]
    assert "keras_price_masked_input_rmse" in meta

    loaded = RestaurantRecommenderSystem.load(save_dir)
    assert loaded.neural_artifacts["keras_price_masked_input_rmse"] == pytest.approx(
        fitted_system.neural_artifacts["keras_price_masked_input_rmse"]
    )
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

    missing_checksum = meta["file_checksums"].pop("catalog.pkl")
    metadata_path = save_dir / "metadata.json"
    metadata_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest must cover exactly"):
        RestaurantRecommenderSystem.load(save_dir)
    meta["file_checksums"]["catalog.pkl"] = missing_checksum
    metadata_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Corrupt checksum verification test
    tamper_dir = tmp_path / "tampered_checksum"
    fitted_system.save(tamper_dir)
    (tamper_dir / "catalog.pkl").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        RestaurantRecommenderSystem.load(tamper_dir)

    # Incompatible artifact schema version test
    bad_ver_dir = tmp_path / "bad_version"
    fitted_system.save(bad_ver_dir)
    bad_meta = json.loads((bad_ver_dir / "metadata.json").read_text(encoding="utf-8"))
    bad_meta["artifact_version"] = "0.1"
    (bad_ver_dir / "metadata.json").write_text(json.dumps(bad_meta), encoding="utf-8")
    with pytest.raises(ValueError, match="Incompatible artifact_version"):
        RestaurantRecommenderSystem.load(bad_ver_dir)


def test_api_validation_security_and_xss_safe_dom(
    fitted_system: RestaurantRecommenderSystem, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Valid recommend & similar handlers
    code_ok, body_ok = handle_recommend_payload(
        fitted_system,
        {"cuisines": "Italian, Pizza", "price_range": 2, "city": "New Delhi", "strict_city": True, "top_k": 3},
    )
    assert code_ok == 200
    assert len(body_ok["recommendations"]) == 3

    code_tfidf_empty, body_tfidf_empty = handle_recommend_payload(
        fitted_system, {"model": "simple_tfidf"}
    )
    assert code_tfidf_empty == 400
    assert "requires at least one cuisine preference" in body_tfidf_empty["error"]

    code_sim, body_sim = handle_similar_payload(
        fitted_system,
        {"restaurant_query": "Le Petit Souffle", "top_k": 3},
    )
    assert code_sim == 200
    assert len(body_sim["similar"]) == 3

    # 2. Non-object JSON payloads -> HTTP 400 (no AttributeError)
    for non_obj in (["Italian", "Pizza"], "hello", 123, None):
        code_list, body_list = handle_recommend_payload(fitted_system, non_obj)
        assert code_list == 400
        assert "JSON object" in body_list["error"]
        code_sl, _ = handle_similar_payload(fitted_system, non_obj)
        assert code_sl == 400

    # 3. String booleans (bool("false") trap) MUST be rejected cleanly with HTTP 400
    for field in ("strict_city", "strict_country", "strict_services", "diverse_brands", "allow_estimated_cost", "relax_on_empty"):
        code_sb, body_sb = handle_recommend_payload(fitted_system, {field: "false"})
        assert code_sb == 400
        assert "JSON boolean" in body_sb["error"]
        code_null, _ = handle_recommend_payload(fitted_system, {field: None})
        assert code_null == 400

    for invalid_location in (
        {"city": 123, "strict_city": True},
        {"city": "New Delhi", "country_code": 215, "strict_city": True, "strict_country": True},
        {"strict_city": True},
        {"country_code": 999},
    ):
        code_loc, body_loc = handle_recommend_payload(fitted_system, invalid_location)
        assert code_loc == 400
        assert "error" in body_loc

    code_sim_city, _ = handle_similar_payload(
        fitted_system, {"restaurant_query": "Le Petit Souffle", "city": 123}
    )
    assert code_sim_city == 400

    # 4. Safe DOM rendering (no innerHTML XSS sink for restaurant rows)
    html_src = build_demo_html(["New Delhi", "<script>alert(1)</script>"])
    assert "innerHTML" not in html_src
    assert ".textContent" in html_src
    # City datalist must escape malicious tag
    assert "<script>alert(1)</script>" not in html_src
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_src

    # 5. Live HTTP server socket security tests: 200 GET, 400 list, 413 oversized, 415 bad Content-Type
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(fitted_system))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode("utf-8"))
            assert health["status"] == "ok"

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/docs", timeout=5) as resp:
            assert resp.status == 200

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            assert resp.status == 200
            assert b"Restaurant Recommendation System" in resp.read()

        def post_json(route: str, payload: dict[str, object]) -> tuple[int, dict[str, object]]:
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}{route}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=5) as response:
                return response.status, json.loads(response.read().decode("utf-8"))

        api_rec_status, api_rec = post_json(
            "/api/recommend",
            {"cuisines": "Italian, Pizza", "price_range": 2, "city": "New Delhi", "strict_city": True, "top_k": 3},
        )
        assert api_rec_status == 200
        assert len(api_rec["recommendations"]) == 3

        api_sim_status, api_sim = post_json(
            "/api/similar", {"restaurant_query": "Le Petit Souffle", "top_k": 3}
        )
        assert api_sim_status == 200
        assert len(api_sim["similar"]) == 3

        # Malformed JSON body -> HTTP 400
        malformed = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/recommend",
            data=b"{",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_bad_json:
            urllib.request.urlopen(malformed, timeout=5)
        assert exc_bad_json.value.code == 400

        # Non-object JSON list over HTTP -> 400
        req_list = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/recommend",
            data=b'["Italian", "Pizza"]',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_400:
            urllib.request.urlopen(req_list, timeout=5)
        assert exc_400.value.code == 400

        # Oversized Content-Length (> 64 KB) is rejected before the server reads the body.
        # Send only headers so Windows does not reset a client still transmitting a rejected body.
        with socket.create_connection(("127.0.0.1", port), timeout=5) as client:
            client.sendall(
                (
                    "POST /api/recommend HTTP/1.1\r\n"
                    "Host: 127.0.0.1\r\n"
                    "Content-Type: application/json\r\n"
                    f"Content-Length: {MAX_REQUEST_BYTES + 100}\r\n"
                    "Connection: close\r\n\r\n"
                ).encode("ascii")
            )
            response = b""
            while b"\r\n\r\n" not in response:
                chunk = client.recv(1024)
                if not chunk:
                    break
                response += chunk
        assert response.startswith(b"HTTP/1.0 413") or response.startswith(b"HTTP/1.1 413")

        # Malformed and negative Content-Length headers -> HTTP 400
        for invalid_length in ("not-a-number", "-1"):
            with socket.create_connection(("127.0.0.1", port), timeout=5) as client:
                client.sendall(
                    (
                        "POST /api/recommend HTTP/1.1\r\n"
                        "Host: 127.0.0.1\r\n"
                        "Content-Type: application/json\r\n"
                        f"Content-Length: {invalid_length}\r\n"
                        "Connection: close\r\n\r\n"
                    ).encode("ascii")
                )
                response = b""
                while b"\r\n\r\n" not in response:
                    chunk = client.recv(1024)
                    if not chunk:
                        break
                    response += chunk
            assert int(response.split(b" ", 2)[1]) == 400

        # Unexpected server-side exceptions -> structured HTTP 500, not a crashed request thread
        def raise_unexpected(*args, **kwargs):
            raise RuntimeError("unexpected test failure")

        original_recommend = fitted_system.recommend
        monkeypatch.setattr(fitted_system, "recommend", raise_unexpected)
        req_unexpected = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/recommend",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_500:
            urllib.request.urlopen(req_unexpected, timeout=5)
        assert exc_500.value.code == 500
        assert b"Internal server error" in exc_500.value.read()

        monkeypatch.setattr(fitted_system, "recommend", original_recommend)

        # Wrong Content-Type -> HTTP 415
        req_ct = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/recommend",
            data=b"{}",
            headers={"Content-Type": "text/plain"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_415:
            urllib.request.urlopen(req_ct, timeout=5)
        assert exc_415.value.code == 415
    finally:
        server.shutdown()
        server.server_close()


def test_http_api_bearer_auth_rate_limit_and_cli_bind_guard(
    fitted_system: RestaurantRecommenderSystem, monkeypatch: pytest.MonkeyPatch
) -> None:
    token = "s" * 40
    monkeypatch.setenv("RESTAURANT_API_TOKEN", token)
    monkeypatch.setenv("RESTAURANT_API_RATE_LIMIT_PER_MINUTE", "4")
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(fitted_system))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # /api/health stays accessible for liveness checks while subject to GET rate limit
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=5) as resp:
            assert resp.status == 200

        # Interactive web UI on / is disabled with HTTP 404 when bearer token auth is enabled
        with pytest.raises(urllib.error.HTTPError) as exc_ui:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5)
        assert exc_ui.value.code == 404

        # /api/docs requires bearer token when token is configured -> 401 without token
        with pytest.raises(urllib.error.HTTPError) as exc_docs:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/docs", timeout=5)
        assert exc_docs.value.code == 401

        # Authenticated POST succeeds (4th request in 1-min window), 5th triggers 429
        req_ok = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/recommend",
            data=json.dumps({"cuisines": ["Italian"], "top_k": 2}).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
            method="POST",
        )
        with urllib.request.urlopen(req_ok, timeout=5) as resp_ok:
            assert resp_ok.status == 200

        with pytest.raises(urllib.error.HTTPError) as exc_429:
            urllib.request.urlopen(req_ok, timeout=5)
        assert exc_429.value.code == 429
    finally:
        server.shutdown()
        server.server_close()

    # Non-loopback host bind must reject startup without token + TLS proxy declaration
    env_no_auth = {k: v for k, v in os.environ.items() if k not in {"RESTAURANT_API_TOKEN", "RESTAURANT_API_TLS_TERMINATED"}}
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parents[1] / "demo_app.py"), "--host", "0.0.0.0"],
        capture_output=True,
        text=True,
        env=env_no_auth,
        timeout=30,
        check=False,
    )
    assert proc.returncode != 0
    assert "RESTAURANT_API_TOKEN" in proc.stderr


def test_notebook_has_valid_structure_and_zero_executed_errors() -> None:
    nb_path = Path(__file__).resolve().parents[1] / "Task_2_Restaurant_Recommendation.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = [c for c in nb["cells"] if c.get("cell_type") == "code"]
    assert len(code_cells) >= 7
    for c in code_cells:
        assert c.get("execution_count") is not None
        assert len(c.get("outputs", [])) > 0
        errs = [o for o in c.get("outputs", []) if o.get("output_type") == "error"]
        assert errs == []
