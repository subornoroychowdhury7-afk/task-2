from __future__ import annotations

import sqlite3
from uuid import uuid4

import pytest

from feedback_store import feedback_storage_mode, save_feedback
from restaurant_recommender import UserPreferences


def test_unsupported_source_currency_country_fails_closed() -> None:
    with pytest.raises(ValueError, match="budget filtering is disabled for country_code=162"):
        UserPreferences(max_cost=1000, country_code=162)


def test_non_budget_recommendations_remain_available_for_country_162() -> None:
    prefs = UserPreferences(country_code=162, strict_country=True)
    assert prefs.country_code == 162


def test_feedback_uses_local_sqlite_fallback_and_persists(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv("RESTAURANT_RECOMMENDER_DATABASE_URL", raising=False)
    db_path = tmp_path / "feedback.sqlite3"
    query_id = str(uuid4())

    timestamp = save_feedback(
        db_path,
        query_id=query_id,
        restaurant_id=101,
        model_strategy="sklearn",
        rank=1,
        feedback="Like",
    )

    with sqlite3.connect(db_path) as connection:
        row = connection.execute(
            "SELECT query_id, restaurant_id, model_strategy, rank, feedback, timestamp_utc "
            "FROM recommendation_feedback"
        ).fetchone()

    assert row is not None
    assert row[:5] == (query_id, 101, "sklearn", 1, "Like")
    assert row[5] == timestamp
    assert "SQLite local fallback" in feedback_storage_mode()


def test_feedback_rejects_invalid_strategy_before_storage(tmp_path) -> None:
    with pytest.raises(ValueError, match="model_strategy"):
        save_feedback(
            tmp_path / "feedback.sqlite3",
            query_id=str(uuid4()),
            restaurant_id=101,
            model_strategy="unknown",
            rank=1,
            feedback="Like",
        )
