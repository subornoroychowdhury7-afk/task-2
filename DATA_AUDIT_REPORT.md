# Dataset Field Audit — Task 2

**Audit scope:** raw `Dataset .csv` on `main`  
**Rows / columns:** 9,551 / 21  
**Expected dataset SHA-256:** `a6dd60a62021bf7e227a7998eb242b40e11b1919c0eb7d4039b1893c541bf33d`  
**Integrity:** the post-merge GitHub Actions checksum step passed for this revision.  
**Interpretation:** this is a source-data audit, not evidence of real-world restaurant accuracy or user satisfaction.

## Executive findings

- No null/missing cells were found in the 9,551 × 21 raw table.
- Nine rows have blank `Cuisines` values.
- No duplicate `Restaurant ID` values were found.
- All tested numeric-domain and service-flag checks returned zero violations.
- Coordinate sentinels are present: 497 rows have both latitude and longitude equal to zero; one row has latitude zero only and one has longitude zero only.
- Replacement-character artifacts (U+FFFD) occur in several source text fields. The table below counts affected rows per field; counts are not additive because a row may be affected in multiple fields.
- Currency metadata has a material semantic ambiguity described below. Do not interpret a clean within-country label count as proof that the currency values are correct.

## Field-level profile

| Field | Missing | Blank | Unique non-null | U+FFFD rows |
|---|---:|---:|---:|---:|
| Restaurant ID | 0 | 0 | 9,551 | 0 |
| Restaurant Name | 0 | 0 | 7,446 | 103 |
| Country Code | 0 | 0 | 15 | 0 |
| City | 0 | 0 | 141 | 54 |
| Address | 0 | 0 | 8,918 | 89 |
| Locality | 0 | 0 | 1,208 | 34 |
| Locality Verbose | 0 | 0 | 1,265 | 66 |
| Longitude | 0 | 0 | 8,120 | 0 |
| Latitude | 0 | 0 | 8,677 | 0 |
| Cuisines | 0 | 9 | 1,825 | 2 |
| Average Cost for two | 0 | 0 | 140 | 0 |
| Currency | 0 | 0 | 12 | 80 |
| Has Table booking | 0 | 0 | 2 | 0 |
| Has Online delivery | 0 | 0 | 2 | 0 |
| Is delivering now | 0 | 0 | 2 | 0 |
| Switch to order menu | 0 | 0 | 1 | 0 |
| Price range | 0 | 0 | 4 | 0 |
| Aggregate rating | 0 | 0 | 33 | 0 |
| Rating color | 0 | 0 | 6 | 0 |
| Rating text | 0 | 0 | 6 | 0 |
| Votes | 0 | 0 | 1,012 | 0 |

## Numeric profile and domain checks

| Numeric field | Zero values | Negative values | Minimum | Maximum |
|---|---:|---:|---:|---:|
| Restaurant ID | 0 | 0 | 53 | 18,500,652 |
| Country Code | 0 | 0 | 1 | 216 |
| Longitude | 498 | 578 | -157.948486 | 174.8320893 |
| Latitude | 498 | 203 | -41.330428 | 55.97698 |
| Average Cost for two | 18 | 0 | 0 | 800,000 |
| Price range | 0 | 0 | 1 | 4 |
| Aggregate rating | 2,148 | 0 | 0 | 4.9 |
| Votes | 1,094 | 0 | 0 | 10,934 |

The 2,148 zero ratings and 1,094 zero-vote rows are not automatically invalid: zero rating is used by this dataset for unrated restaurants, and zero votes can be a legitimate count. Eighteen zero-cost rows are treated by the recommender's explicit missing-original-cost policy; they must not be represented as observed free meals.

The following explicit checks returned **0 violations**:

- Aggregate rating outside [0, 5]
- Price range outside {1, 2, 3, 4}
- Negative votes
- Negative average cost
- Latitude outside [-90, 90]
- Longitude outside [-180, 180]
- Unexpected values outside yes/no for all four service/menu flags

## Coordinate anomalies

| Condition | Rows |
|---|---:|
| Latitude = 0 and longitude = 0 | 497 |
| Latitude = 0 and longitude != 0 | 1 |
| Longitude = 0 and latitude != 0 | 1 |
| Missing latitude | 0 |
| Missing longitude | 0 |

The both-zero coordinates are a sentinel-like missing-location pattern, not valid geolocations. The two partial-zero records should remain separately flagged; do not silently treat either as a valid point.

## Currency audit

Each country code has one distinct source currency label in this snapshot, but the labels are not semantically reliable:

| Country code | Rows | Raw currency label |
|---:|---:|---|
| 1 | 8,652 | Indian Rupees(Rs.) |
| 14 | 24 | Dollar($) |
| 30 | 60 | Brazilian Real(R$) |
| 37 | 4 | Dollar($) |
| 94 | 21 | Indonesian Rupiah(IDR) |
| 148 | 40 | NewZealand($) |
| 162 | 22 | Botswana Pula(P) |
| 166 | 20 | Qatari Rial(QR) |
| 184 | 20 | Dollar($) |
| 189 | 60 | Rand(R) |
| 191 | 20 | Sri Lankan Rupee(LKR) |
| 208 | 34 | Turkish Lira(TL) |
| 214 | 60 | Emirati Diram(AED) |
| 215 | 80 | Pounds(��) |
| 216 | 434 | Dollar($) |

Important interpretation and implementation risks:

1. Country code 162 is mapped to the Philippines by the project's country-code map, but all 22 source rows say `Botswana Pula(P)`. This is a suspicious source-data mismatch. The audit does not guess the correct unit or rewrite the costs.
2. The generic `Dollar($)` label is shared by country codes 14, 37, 184 and 216 (Australia, Canada, Singapore and the United States in the project map). Those are not interchangeable currencies. The correction merged in PR #8 changes learned cost-statistics keys to `Country Code + Currency_Clean`, requires `country_code` for monetary budgets, and validates that an optional currency label occurs in the selected country. It does not claim that the raw source label is a validated ISO currency identity.
3. The 80 UK rows contain a replacement-character spelling of Pounds in the raw source. The existing explicit `CURRENCY_FIXES` repair addresses the known string corruption, but this does not resolve the generic-dollar ambiguity.

**Remaining data limitation and fail-closed application behavior:** country-scoped partitions prevent the model from pooling same-named currency labels across countries, but source currency metadata itself remains unverified. In particular, country code 162 maps to the Philippines in the application country map while all 22 corresponding source rows carry `Botswana Pula(P)`. The application now rejects monetary `max_cost` queries for country code 162 with an explicit validation error; non-budget recommendation queries remain available. This is a fail-closed mitigation, not a correction of the underlying source data. Do not patch source currency labels or infer exchange rates without authoritative provenance. The generic `Dollar($)` labels also remain semantically ambiguous across multiple countries; country scoping is not currency verification.

## Limitations

- This audit checks structural and selected domain rules; it cannot establish that restaurant names, addresses, currencies, costs, ratings, or coordinates are factually correct in the real world.
- A single currency label within a country is a consistency check only, not semantic validation.
- No user interaction, booking, satisfaction, or human-evaluation data is present in this dataset.
- The audit is tied to the dataset checksum above. Re-run it whenever the dataset changes.
