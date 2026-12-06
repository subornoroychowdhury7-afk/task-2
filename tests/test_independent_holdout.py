from __future__ import annotations

import pandas as pd
import pytest

from scripts.create_independent_holdout import make_brand_disjoint_split


def test_brand_disjoint_split_has_no_group_overlap() -> None:
    cleaned = pd.DataFrame({
        "Canonical_Brand": [f"brand-{i}" for i in range(30) for _ in range(2)]
    })
    train, holdout, audit = make_brand_disjoint_split(cleaned, test_size=0.2, random_state=7)

    train_groups = set(cleaned.iloc[train]["Canonical_Brand"])
    holdout_groups = set(cleaned.iloc[holdout]["Canonical_Brand"])
    assert train
    assert holdout
    assert train_groups.isdisjoint(holdout_groups)
    assert audit["brand_group_overlap"] == 0
    assert len(train) + len(holdout) == len(cleaned)


@pytest.mark.parametrize("test_size", [0.0, 0.01, 0.41, 1.0])
def test_brand_disjoint_split_rejects_invalid_fraction(test_size: float) -> None:
    cleaned = pd.DataFrame({"Canonical_Brand": ["a", "b", "c", "d"]})
    with pytest.raises(ValueError, match="test_size"):
        make_brand_disjoint_split(cleaned, test_size=test_size)


def test_brand_disjoint_split_rejects_null_groups() -> None:
    cleaned = pd.DataFrame({"Canonical_Brand": ["a", None, "b"]})
    with pytest.raises(ValueError, match="null"):
        make_brand_disjoint_split(cleaned)
