"""Regression tests for the catalog's lossy restaurant-name encoding repairs."""

from __future__ import annotations

import pandas as pd

from restaurant_recommender import (
    RESTAURANT_NAME_FIXES,
    RESTAURANT_NAME_UNRESOLVED,
    clean_restaurants_deterministic,
    repair_restaurant_names,
    resolve_dataset_path,
)


def test_known_name_is_repaired_and_original_is_preserved() -> None:
    raw = pd.DataFrame(
        {
            "Restaurant ID": [17059012],
            "Restaurant Name": ["Hollerbach's Willow Tree Caf\ufffd\ufffd"],
        }
    )

    cleaned, audit = repair_restaurant_names(raw)

    assert cleaned.loc[0, "Restaurant Name"] == "Hollerbach's Willow Tree Café"
    assert cleaned.loc[0, "Restaurant_Name_Raw"] == "Hollerbach's Willow Tree Caf\ufffd\ufffd"
    assert cleaned.loc[0, "Restaurant_Name_Encoding_Status"] == "repaired"
    assert audit["restaurant_name_encoding_repaired_rows"] == 1


def test_unrecoverable_name_uses_neutral_id_fallback() -> None:
    raw_name = "They\ufffd_\ufffd\ufffd\ufffd\ufffd"
    raw = pd.DataFrame(
        {
            "Restaurant ID": [18371428],
            "Restaurant Name": [raw_name],
        }
    )

    cleaned, audit = repair_restaurant_names(raw)

    assert cleaned.loc[0, "Restaurant Name"] == "Restaurant listing #18371428"
    assert cleaned.loc[0, "Restaurant_Name_Raw"] == raw_name
    assert cleaned.loc[0, "Restaurant_Name_Encoding_Status"] == "unresolved_fallback"
    assert audit["restaurant_name_encoding_unresolved_rows"] == 1


def test_all_corrupted_dataset_names_are_accounted_for_and_cleaned() -> None:
    dataset = pd.read_csv(resolve_dataset_path(), encoding="utf-8-sig")
    corrupted_mask = dataset["Restaurant Name"].astype(str).str.contains(
        "\ufffd", regex=False
    )
    corrupted_names = set(dataset.loc[corrupted_mask, "Restaurant Name"])

    assert int(corrupted_mask.sum()) == 103
    assert len(corrupted_names) == 92
    assert corrupted_names == set(RESTAURANT_NAME_FIXES) | set(RESTAURANT_NAME_UNRESOLVED)
    assert len(RESTAURANT_NAME_FIXES) == 87
    assert len(RESTAURANT_NAME_UNRESOLVED) == 5

    cleaned, audit = clean_restaurants_deterministic(dataset)

    assert not cleaned["Restaurant Name"].astype(str).str.contains(
        "\ufffd", regex=False
    ).any()
    assert audit["restaurant_name_encoding_affected_rows"] == 103
    assert audit["restaurant_name_encoding_affected_unique_values"] == 92
    assert audit["restaurant_name_encoding_repaired_rows"] == 97
    assert audit["restaurant_name_encoding_unresolved_rows"] == 6
    assert audit["restaurant_name_encoding_unresolved_unique_values"] == 5
    assert cleaned["Restaurant_Name_Raw"].equals(dataset["Restaurant Name"].astype(str).str.strip())
