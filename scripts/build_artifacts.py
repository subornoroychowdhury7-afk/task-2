"""Train once and create the verified bundle used by the Streamlit app."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from restaurant_recommender import (  # noqa: E402
    ARTIFACT_FILENAMES,
    RestaurantRecommenderSystem,
    compute_file_sha256,
    resolve_dataset_path,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT_DIR / "artifacts")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    output_dir = args.output if args.output.is_absolute() else ROOT_DIR / args.output
    dataset_path = resolve_dataset_path(args.dataset)
    recommender = RestaurantRecommenderSystem(random_state=args.seed).fit(
        dataset_path, epochs=args.epochs
    )
    artifact_dir = recommender.save(output_dir)

    # Loading the bundle verifies its version and all six SHA-256 checksums before use.
    RestaurantRecommenderSystem.load(artifact_dir)
    print(f"Verified artifact directory: {artifact_dir}")
    print(f"Dataset SHA-256: {compute_file_sha256(dataset_path)}")
    print(f"Verified files: {len(ARTIFACT_FILENAMES)}")
    for filename in ARTIFACT_FILENAMES:
        path = artifact_dir / filename
        print(f"{filename}: {path.stat().st_size:,} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
