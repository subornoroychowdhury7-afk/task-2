"""Minimal SQLite storage for optional, non-identifying recommendation feedback."""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from numbers import Integral
from pathlib import Path
from uuid import UUID

FEEDBACK_DB_ENV = "RESTAURANT_RECOMMENDER_FEEDBACK_DB"
FEEDBACK_VALUES = ("Like", "Dislike", "Not interested")
MODEL_STRATEGIES = ("sklearn", "pytorch", "keras", "simple_tfidf", "popularity")


def resolve_feedback_db_path() -> Path:
    """Resolve the local feedback database path, defaulting to the repository directory."""
    configured = Path(os.environ.get(FEEDBACK_DB_ENV, "feedback.sqlite3"))
    if not configured.is_absolute():
        configured = Path(__file__).resolve().parent / configured
    return configured.resolve()


def save_feedback(
    db_path: str | Path,
    *,
    query_id: str,
    restaurant_id: int,
    model_strategy: str,
    rank: int,
    feedback: str,
) -> str:
    """Insert or update one user's feedback for a restaurant in a recommendation query."""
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

    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    path = Path(db_path).expanduser().resolve()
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
            (canonical_query_id, int(restaurant_id), model_strategy, int(rank), feedback, timestamp),
        )
    return timestamp
