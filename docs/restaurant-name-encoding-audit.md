# Restaurant-name encoding audit

## Scope and source integrity

The checked-in 9,551-row, 21-column Zomato catalog contains lossy text replacement characters (U+FFFD) in the `Restaurant Name` field. The uploaded `Dataset (2).csv` has SHA-256:

`a6dd60a62021bf7e227a7998eb242b40e11b1919c0eb7d4039b1893c541bf33d`

This matches the repository's existing `DATASET_SHA256`. The source CSV is intentionally not rewritten: the damaged bytes cannot be reconstructed by changing the CSV reader's encoding after U+FFFD has already been stored.

## Audit results

| Measure | Result |
|---|---:|
| Catalog rows | 9,551 |
| Rows with a damaged restaurant name | 103 |
| Distinct damaged name strings | 92 |
| Explicit name repairs | 87 distinct strings / 97 rows |
| Unrecoverable strings | 5 distinct strings / 6 rows |

The correction layer uses an explicit dictionary, not a broad character substitution. It covers common diacritics and locale-specific spellings, including Portuguese, French, German, Spanish and Turkish names. Examples include **Hollerbach's Willow Tree Café**, **Aprazível**, **Taypá**, **Döner Grill**, **Häagen-Dazs**, **Emirgan Sütiş**, and **Karaköy Güllüoğlu**.

A small number of repairs are corroborated by published business references, including the official Aprazível website (https://www.aprazivel.com.br/), the Taypá listing (https://veja.abril.com.br/comer-e-beber/brasilia/estabelecimento/taypa/), Hollerbach's listing (https://www.historicdowntownsanford.com/sanford-fl/restaurants/hollerbachs-willow-tree-cafe/), the official Çukurağa Sofrası website (https://www.cukuraga.com.tr/), the official Özçelik Aspava website (https://ozcelikaspava.com/), and the official Tavacı Recep Usta website (https://tavacirecepusta.com.tr/). These are historical catalog-name repairs, not claims that every listing is currently operating.

## Names not reconstructed

The following strings are too damaged to restore confidently from the catalog alone:

- `bu��no` (2 rows)
- `West��ross` (1 row)
- `Chhalava - �__Lava` (1 row)
- `They�_����` (1 row)
- `KBC�_` (1 row)

They are displayed as `Restaurant listing #<Restaurant ID>` rather than showing mojibake or inventing a spelling. The original source text is retained in `Restaurant_Name_Raw`, and each row is marked `unresolved_fallback` in `Restaurant_Name_Encoding_Status`.

## Implementation

- `RESTAURANT_NAME_FIXES` is the versioned, explicit repair dictionary.
- `repair_restaurant_names()` preserves the original string and returns audit counts.
- `clean_restaurants_deterministic()` applies the repairs during normal preprocessing.
- `RestaurantRecommenderSystem.load()` applies the same repairs to the existing saved catalog after checksum verification. This makes the live Streamlit/API catalog display the repaired names without retraining models or changing the six-file artifact bundle.
- Canonical brand keys are recomputed from repaired names; unresolved rows use their preserved raw value to avoid changing their brand identity based on the fallback label.
- Regression tests assert that every corrupted source name is either explicitly repaired or explicitly listed as unresolved, and that no U+FFFD remains in the displayed restaurant-name column.

## Scope limitation

This change addresses the `Restaurant Name` field only. The source catalog also contains damaged characters in other fields (for example, address, locality and currency); those require a separate field-specific audit and must not be silently altered by this name-correction layer.
