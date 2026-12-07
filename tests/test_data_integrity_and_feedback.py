from __future__ import annotations

import builtins
import hashlib
import json
import sqlite3
import sys
import types
from uuid import uuid4

import pytest

from feedback_store import feedback_storage_mode, save_feedback
from restaurant_recommender import RestaurantRecommenderSystem, UserPreferences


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


def test_feedback_postgres_mode_executes_and_reports_missing_driver(monkeypatch) -> None:
    monkeypatch.setenv("RESTAURANT_RECOMMENDER_DATABASE_URL", "postgresql://user:pass@localhost:5432/db")
    assert "PostgreSQL configured" in feedback_storage_mode()

    executed: list[tuple[str, tuple[object, ...] | None]] = []

    class _FakeConn:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def execute(self, sql: str, params=None):
            executed.append((sql, params))

    fake_psycopg = types.ModuleType("psycopg")
    fake_psycopg.connect = lambda dsn, connect_timeout=5: _FakeConn()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "psycopg", fake_psycopg)

    ts = save_feedback(
        query_id=str(uuid4()),
        restaurant_id=77,
        model_strategy="sklearn",
        rank=1,
        feedback="Like",
    )
    assert ts.endswith("+00:00")
    assert len(executed) == 2

    monkeypatch.delitem(sys.modules, "psycopg", raising=False)
    real_import = builtins.__import__

    def _no_psycopg(name, *args, **kwargs):
        if name == "psycopg":
            raise ImportError("mocked missing psycopg")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_psycopg)
    with pytest.raises(RuntimeError, match="psycopg is not installed"):
        save_feedback(
            query_id=str(uuid4()),
            restaurant_id=77,
            model_strategy="sklearn",
            rank=1,
            feedback="Like",
        )


def test_load_requires_signing_key_when_signature_enforcement_enabled(tmp_path, monkeypatch) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    checksums = {}
    for fname in (
        "catalog.pkl",
        "sklearn_pipeline.joblib",
        "arrays.npz",
        "pytorch_autoencoder.pt",
        "keras_model.keras",
        "keras_embedder.keras",
    ):
        fpath = bundle / fname
        fpath.write_bytes(b"ok")
        checksums[fname] = hashlib.sha256(b"ok").hexdigest()
    (bundle / "metadata.json").write_text(
        json.dumps({"artifact_version": "2.2", "file_checksums": checksums}),
        encoding="utf-8",
    )
    monkeypatch.delenv("RESTAURANT_ARTIFACT_SIGNING_KEY", raising=False)
    monkeypatch.setenv("RESTAURANT_ARTIFACT_REQUIRE_SIGNATURE", "1")
    with pytest.raises(ValueError, match="RESTAURANT_ARTIFACT_SIGNING_KEY is not configured"):
        RestaurantRecommenderSystem.load(bundle)
