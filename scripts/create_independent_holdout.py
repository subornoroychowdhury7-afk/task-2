#!/usr/bin/env python3
"""Create a brand-disjoint holdout that must remain untouched during model development.

The generated CSVs and manifest are private local evaluation inputs. Do not commit
or upload the holdout CSV, inspect it during tuning, or regenerate it after seeing
results. This script creates a split; it does not claim recommendation relevance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from restaurant_recommender import clean_restaurants_deterministic, resolve_dataset_path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_brand_disjoint_split(
    cleaned: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 20261206,
) -> tuple[list[int], list[int], dict[str, Any]]:
    """Split row positions by the project's documented heuristic brand groups."""
    if not 0.05 <= test_size <= 0.40:
        raise ValueError("test_size must be between 0.05 and 0.40.")
    if "Canonical_Brand" not in cleaned:
        raise ValueError("cleaned data must contain Canonical_Brand.")
    if cleaned["Canonical_Brand"].isna().any():
        raise ValueError("Canonical_Brand contains null groups; refusing an unsafe split.")
    if cleaned["Canonical_Brand"].nunique() < 2:
        raise ValueError("At least two distinct brand groups are required.")

    positions = list(range(len(cleaned)))
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_pos, holdout_pos = next(
        splitter.split(positions, groups=cleaned["Canonical_Brand"].astype(str))
    )
    train_groups = set(cleaned.iloc[train_pos]["Canonical_Brand"].astype(str))
    holdout_groups = set(cleaned.iloc[holdout_pos]["Canonical_Brand"].astype(str))
    overlap = train_groups & holdout_groups
    if overlap:
        raise RuntimeError(f"Brand leakage detected across split: {len(overlap)} groups.")

    audit = {
        "split_strategy": "GroupShuffleSplit by Canonical_Brand heuristic",
        "test_size_requested": test_size,
        "random_state": random_state,
        "train_rows": int(len(train_pos)),
        "holdout_rows": int(len(holdout_pos)),
        "train_brand_groups": int(len(train_groups)),
        "holdout_brand_groups": int(len(holdout_groups)),
        "brand_group_overlap": 0,
        "brand_group_definition": "extract_canonical_brand heuristic; not an authoritative Brand_ID",
    }
    return train_pos.tolist(), holdout_pos.tolist(), audit


def create_holdout(
    dataset_path: Path,
    output_dir: Path,
    test_size: float = 0.20,
    random_state: int = 20261206,
) -> dict[str, Any]:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"{output_dir} already contains files. Refusing to overwrite a locked holdout."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(dataset_path, encoding="utf-8-sig")
    cleaned, _ = clean_restaurants_deterministic(raw)
    train_pos, holdout_pos, audit = make_brand_disjoint_split(
        cleaned, test_size=test_size, random_state=random_state
    )

    train_path = output_dir / "train_development.csv"
    holdout_path = output_dir / "holdout_private.csv"
    raw.iloc[train_pos].to_csv(train_path, index=False)
    raw.iloc[holdout_pos].to_csv(holdout_path, index=False)

    manifest = {
        "dataset_sha256": sha256_file(dataset_path),
        "train_csv_sha256": sha256_file(train_path),
        "holdout_csv_sha256": sha256_file(holdout_path),
        "source_rows": int(len(raw)),
        **audit,
        "created_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "rules": [
            "Fit all preprocessing, encoders, ranking models, and thresholds on train_development.csv only.",
            "Do not inspect holdout_private.csv or use it for feature/model/threshold selection.",
            "Evaluate the frozen model once; report this as brand-disjoint catalog proxy evaluation.",
            "The brand key is heuristic; zero overlap is only as reliable as that grouping heuristic.",
            "This dataset has no user relevance labels. Do not call catalog proxy metrics human relevance or business outcomes.",
        ],
    }
    manifest_path = output_dir / "holdout_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=None, help="Source restaurant CSV.")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("evaluation_private/independent_holdout"),
        help="Private output directory (ignored by git).",
    )
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--random-state", type=int, default=20261206)
    args = parser.parse_args()
    source = resolve_dataset_path(args.dataset)
    manifest = create_holdout(source, args.output_dir, args.test_size, args.random_state)
    print(json.dumps(manifest, indent=2))
    print("\nHoldout created. Keep holdout_private.csv private and untouched until the model is frozen.")


if __name__ == "__main__":
    main()
