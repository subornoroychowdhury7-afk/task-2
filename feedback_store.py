"""Minimal, non-identifying recommendation feedback storage.

SQLite is the local-development fallback. Set RESTAURANT_RECOMMENDER_DATABASE_URL
to a managed PostgreSQL connection string for durable hosted storage.
"""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from numbers import Integral
from pathlib import Path
from uuid import UUID

FEEDBACK_DB_ENV = "RESTAURANT_RECOMMENDER_FEEDBACK_DB"
DATABASE_URL_ENV = "RESTAURANT_RECOMMENDER_DATABASE_URL"
FEEDBACK_VALUES = ("Like", "Dislike", "Not interested")
MODEL_STRATEGIES = ("sklearn", "pytorch", "keras", "simple_tfidf", "popularity")


def resolve_feedback_db_path() -> Path:
    """Resolve the local SQLite path; ignored when PostgreSQL is configured."""
    configured = Path(os.environ.get(FEEDBACK_DB_ENV, "feedback.sqlite3"))
    if not configured.is_absolute():
        configured = Path(__file__).resolve().parent / configured
    return configured.resolve()


def feedback_storage_mode() -> str:
    """Return a safe status label without exposing connection details."""
    if os.environ.get(DATABASE_URL_ENV):
        return "PostgreSQL configured (external persistent database)"
    return "SQLite local fallback (ephemeral on hosts without a persistent volume)"


def _validate_feedback(
    *,
    query_id: str,
    restaurant_id: int,
    model_strategy: str,
    rank: int,
    feedback: str,
) -> tuple[str, int, str, int, str]:
    try:
        canonical_query_id = str(UUID(query_id))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError("query_id must be a valid UUID.") from exc

    if isinstance(restaurant_id, bool) or not isinstance(restaurant_id, Integral):
        raise ValueError("restaurant_id must be an integer.")
    if restaurant_id < 1:
        raise ValueError("restaurant_id must be positive.")
    if isinstance(rank, bool) or not isinstance(rank, Integral) or rank < 1:
        raise ValueError("rank must be a positive integer.")
    if model_strategy not in MODEL_STRATEGIES:
        raise ValueError("model_strategy is not a supported strategy.")
    if feedback not in FEEDBACK_VALUES:
        raise ValueError("feedback must be Like, Dislike, or Not interested.")
    return canonical_query_id, int(restaurant_id), model_strategy, int(rank), feedback


def _save_sqlite(
    path: Path,
    values: tuple[str, int, str, int, str],
    timestamp: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path, timeout=5.0) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS recommendation_feedback (
                query_id TEXT NOT NULL,
                restaurant_id INTEGER NOT NULL,
                model_strategy TEXT NOT NULL,
                rank INTEGER NOT NULL CHECK (rank > 0),
                feedback TEXT NOT NULL CHECK (feedback IN ('Like', 'Dislike', 'Not interested')),
                timestamp_utc TEXT NOT NULL,
                PRIMARY KEY (query_id, restaurant_id)
            )
            """
        )
        connection.execute(
            """
            INSERT INTO recommendation_feedback
                (query_id, restaurant_id, model_strategy, rank, feedback, timestamp_utc)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(query_id, restaurant_id) DO UPDATE SET
                model_strategy = excluded.model_strategy,
                rank = excluded.rank,
                feedback = excluded.feedback,
                timestamp_utc = excluded.timestamp_utc
            """,
            (*values, timestamp),
        )


def _save_postgres(
    database_url: str,
    values: tuple[str, int, str, int, str],
    timestamp: str,
) -> None:
    try:
        import psycopg
    except ImportError as exc:
        raise RuntimeError(
            "PostgreSQL feedback is configured but psycopg is not installed. "
            "Install requirements-postgres.txt."
        ) from exc

    with psycopg.connect(database_url, connect_timeout=5) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS recommendation_feedback (
                query_id TEXT NOT NULL,
                restaurant_id BIGINT NOT NULL CHECK (restaurant_id > 0),
                model_strategy TEXT NOT NULL,
                rank INTEGER NOT NULL CHECK (rank > 0),
                feedback TEXT NOT NULL CHECK (feedback IN ('Like', 'Dislike', 'Not interested')),
                timestamp_utc TEXT NOT NULL,
                PRIMARY KEY (query_id, restaurant_id)
            )
            """
        )
        connection.execute(
            """
            INSERT INTO recommendation_feedback
                (query_id, restaurant_id, model_strategy, rank, feedback, timestamp_utc)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (query_id, restaurant_id) DO UPDATE SET
                model_strategy = EXCLUDED.model_strategy,
                rank = EXCLUDED.rank,
                feedback = EXCLUDED.feedback,
                timestamp_utc = EXCLUDED.timestamp_utc
            """,
            (*values, timestamp),
        )


def save_feedback(
    db_path: str | Path | None = None,
    *,
    query_id: str,
    restaurant_id: int,
    model_strategy: str,
    rank: int,
    feedback: str,
) -> str:
    """Insert/update one response using PostgreSQL when configured, else local SQLite."""
    values = _validate_feedback(
        query_id=query_id,
        restaurant_id=restaurant_id,
        model_strategy=model_strategy,
        rank=rank,
        feedback=feedback,
    )
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    database_url = os.environ.get(DATABASE_URL_ENV)
    if database_url:
        _save_postgres(database_url, values, timestamp)
    else:
        _save_sqlite(Path(db_path).expanduser().resolve() if db_path else resolve_feedback_db_path(), values, timestamp)
    return timestamp
