"""Content-Based Restaurant Recommendation System (Task 2 — Cognifyz ML).

Provides fit-safe, two-stage preprocessing and recommendation modelling. Statistical transformations and encoders are fitted on the training partition; a normal stratified item split can still share heuristic restaurant-name groups across partitions.
  Stage 1 (Deterministic row-level cleaning): UTF-8 artifact fixes, anomaly/missingness
      indicators (distinguishing 497 both-zero vs. 2 partially-zero GPS records),
      cuisine tag cleaning, canonical brand heuristics, and fixed-scale price tiering.
  Stage 2 (Training-fit statistical transformations via StatisticalPreprocessor):
      non-zero cost medians, training-only valid city centroids for macro fallback,
      within-currency log statistics & frozen training ECDF percentiles, Bayesian rating
      priors (C, m), and quality normalization bounds fitted strictly on df_train.

Benchmarks five recommendation engines:
  1. Popularity Baseline (non-personalized Bayesian credibility ranking)
  2. Simple Cuisine TF-IDF Baseline (single-block cuisine cosine similarity)
  3. Scikit-Learn Weighted Multi-Criteria Cosine Engine (cuisine + price tier &
     within-currency percentile + service flags + city/country + Bayesian quality)
  4. PyTorch Denoising Representation Autoencoder (32-D L2-normalized latent space)
  5. Keras Multi-Task Content, Quality & Price Network (uses recon, quality & price heads)
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import logging
import math
import os
import platform
import re
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Configure Keras home & backend cleanly (supports TensorFlow when installed, else PyTorch)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_HOME", str(Path(tempfile.gettempdir()) / "keras_cache"))
if importlib.util.find_spec("tensorflow") is None:
    os.environ.setdefault("KERAS_BACKEND", "torch")

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

from artifact_signing import verify_manifest_signature

logger = logging.getLogger(__name__)

# Exact SHA-256 checksum of Dataset .csv for provenance and integrity verification
DATASET_SHA256 = "a6dd60a62021bf7e227a7998eb242b40e11b1919c0eb7d4039b1893c541bf33d"
ARTIFACT_SCHEMA_VERSION = "2.2"
ARTIFACT_FILENAMES = (
    "catalog.pkl",
    "sklearn_pipeline.joblib",
    "arrays.npz",
    "pytorch_autoencoder.pt",
    "keras_model.keras",
    "keras_embedder.keras",
)

# Deterministic country-code map verified against Dataset .csv city/currency groups
COUNTRY_CODE_MAP: dict[int, str] = {
    1: "India",
    14: "Australia",
    30: "Brazil",
    37: "Canada",
    94: "Indonesia",
    148: "New Zealand",
    162: "Philippines",
    166: "Qatar",
    184: "Singapore",
    189: "South Africa",
    191: "Sri Lanka",
    208: "Turkey",
    214: "UAE",
    215: "United Kingdom",
    216: "United States",
}

PROTOCOL_B_ANCHOR_CRITERIA = (
    "held-out validation anchor; at least 2 cuisine tags; Is_Rated=1; Aggregate rating >= 3.5; "
    "and at least {required_country_rows} validation rows in the same country (anchor included)"
)
PROTOCOL_B_CI_METHOD = "95% percentile cluster bootstrap resampling Canonical_Brand groups"

CITY_FIXES: dict[str, str] = {
    "Bras\ufffd_lia": "Brasília",
    "S\ufffd\ufffdo Paulo": "São Paulo",
    "\ufffd\ufffdstanbul": "İstanbul",
}

CUISINE_FIXES: dict[str, str] = {
    "D\ufffd_ner": "Döner",
    "B\ufffd_rek": "Börek",
}

CURRENCY_FIXES: dict[str, str] = {
    "Pounds(\ufffd\ufffd)": "Pounds(£)",
}

# Explicit, reviewed repairs for damaged restaurant-name strings in Dataset .csv.
# The original source value is retained in Restaurant_Name_Raw for auditability.
RESTAURANT_NAME_FIXES: dict[str, str] = {
    "Caf\ufffd\ufffd Daniel Briand": "Café Daniel Briand",
    "Pizza \ufffd\ufffd Bessa": "Pizza à Bessa",
    "Sandubas Caf\ufffd\ufffd": "Sandubas Café",
    "Tayp\ufffd\ufffd": "Taypá",
    "Manzu\ufffd\ufffd": "Manzuá",
    "Braseiro da G\ufffd\ufffdvea": "Braseiro da Gávea",
    "Zaz\ufffd\ufffd Bistr\ufffd\ufffd Tropical": "Zazá Bistrô Tropical",
    "Fil\ufffd\ufffd de Ouro": "Filé de Ouro",
    "Apraz\ufffd_vel": "Aprazível",
    "Terra\ufffd_o It\ufffd\ufffdlia": "Terraço Itália",
    "Divino Fog\ufffd\ufffdo": "Divino Fogão",
    "Esquina Mocot\ufffd_": "Esquina Mocotó",
    "Cev\ufffd_che Tapas Bar & Restaurant": "Ceviche Tapas Bar & Restaurant",
    "Caf\ufffd\ufffd Tu Tu Tango": "Café Tu Tu Tango",
    "Hollerbach's Willow Tree Caf\ufffd\ufffd": "Hollerbach's Willow Tree Café",
    "MoMo Caf\ufffd\ufffd - Courtyard By Marriott": "MoMo Café - Courtyard By Marriott",
    "Caf\ufffd\ufffd Bogchi": "Café Bogchi",
    "Caf\ufffd\ufffd Kitchen": "Café Kitchen",
    "Gallery Caf\ufffd\ufffd - Hyatt Place": "Gallery Café - Hyatt Place",
    "Longitude 77\ufffd\ufffd03' Bar - Le Meridien Gurgaon": "Longitude 77°03' Bar - Le Meridien Gurgaon",
    "Queens Caf\ufffd\ufffd": "Queens Café",
    "Caf\ufffd\ufffd Gramophone": "Café Gramophone",
    "M Cr\ufffd\ufffdme": "M Crème",
    "Chawla's\ufffd_": "Chawla's",
    "Caf\ufffd\ufffd Burger BC": "Café Burger BC",
    "The Basement Caf\ufffd\ufffd": "The Basement Café",
    "Caf\ufffd\ufffd Riverrun": "Café Riverrun",
    "Con\ufffd_u": "Conçu",
    "Sahib\ufffd\ufffds Barbeque by Ohri\ufffd\ufffds": "Sahib's Barbeque by Ohri's",
    "Hobnob Gourmet Caf\ufffd\ufffdbar": "Hobnob Gourmet Cafébar",
    "Chemistry Caf\ufffd\ufffd": "Chemistry Café",
    "NESCAF\ufffd Illusions": "NESCAFÉ Illusions",
    "It\ufffd\ufffds Sinful": "It's Sinful",
    "Caf\ufffd\ufffd MRP": "Café MRP",
    "D\ufffd_ner Grill": "Döner Grill",
    "Caf\ufffd\ufffd Healthilicious": "Café Healthilicious",
    "LaBont\ufffd\ufffd": "LaBonté",
    "The Walled City - Caf\ufffd\ufffd & Lounge": "The Walled City - Café & Lounge",
    "Bon App\ufffd\ufffdtit": "Bon Appétit",
    "Cottage Caf\ufffd\ufffd by Smoothie factory": "Cottage Café by Smoothie factory",
    "Dialogue Lounge & Caf\ufffd\ufffd": "Dialogue Lounge & Café",
    "Ping's Caf\ufffd\ufffd Orient": "Ping's Café Orient",
    "Delhite P\ufffd\ufffdtisserie": "Delhite Pâtisserie",
    "Arabian & Turkish Caf\ufffd\ufffd": "Arabian & Turkish Café",
    "Die B\ufffd_ckerei": "Die Bäckerei",
    "High Street Caf\ufffd\ufffd": "High Street Café",
    "The Junkyard Caf\ufffd\ufffd": "The Junkyard Café",
    "AMPM Caf\ufffd\ufffd & Bar": "AMPM Café & Bar",
    "Caf\ufffd\ufffd Foreground": "Café Foreground",
    "Rosart\ufffd\ufffd Chocolate": "Rosarté Chocolate",
    "Caf\ufffd\ufffd Befikre": "Café Befikre",
    "Caf\ufffd\ufffd 101": "Café 101",
    "Tin Town Caf\ufffd\ufffd": "Tin Town Café",
    "Superstar Caf\ufffd\ufffd": "Superstar Café",
    "H\ufffd_agen-Dazs": "Häagen-Dazs",
    "The Fashion Street Caf\ufffd\ufffd": "The Fashion Street Café",
    "Hearken Caf\ufffd\ufffd": "Hearken Café",
    "Remember Me Caf\ufffd\ufffd": "Remember Me Café",
    "4 Barrels Caf\ufffd\ufffd & Lounge": "4 Barrels Café & Lounge",
    "Caf\ufffd\ufffd Knosh - The Leela Ambience Convention Hotel": "Café Knosh - The Leela Ambience Convention Hotel",
    "The Village Caf\ufffd\ufffd": "The Village Café",
    "Phonebooth Caf\ufffd\ufffd": "Phonebooth Café",
    "Caf\ufffd\ufffd Doo Ghoont": "Café Doo Ghoont",
    "TBH \ufffd\ufffd\ufffd To Be Healthy": "TBH - To Be Healthy",
    "Caff\ufffd\ufffd La Poya": "Caffè La Poya",
    "More Than Caf\ufffd\ufffd": "More Than Café",
    "Elixir Health Caf\ufffd\ufffd": "Elixir Health Café",
    "#Urban Caf\ufffd\ufffd": "#Urban Café",
    "The Chickmunks Caf\ufffd\ufffd": "The Chickmunks Café",
    "Chef's Basket Pop Up Caf\ufffd\ufffd": "Chef's Basket Pop Up Café",
    "Saut\ufffd\ufffded Stories": "Sautéed Stories",
    "Freshco - The Health Caf\ufffd\ufffd": "Freshco - The Health Café",
    "Eden Noodles Cafe \ufffd__·\ufffd_\ufffd\ufffd_\ufffd\ufffd_\ufffd\ufffd": "Eden Noodles Cafe",
    "Grand Caf\ufffd\ufffd & Beach": "Grand Café & Beach",
    "Masaba\ufffd\ufffd۱ Kebap\ufffd_۱s۱": "Masabaşı Kebapçısı",
    "Me\ufffd\ufffdhur Tavac۱ Recep Usta": "Meşhur Tavacı Recep Usta",
    "\ufffdukura\ufffd\ufffda Sofras۱": "Çukurağa Sofrası",
    "Me\ufffd\ufffdhur \ufffd_z\ufffd_elik Aspava": "Meşhur Özçelik Aspava",
    "Masaba\ufffd\ufffd۱": "Masabaşı",
    "D\ufffd_vero\ufffd\ufffdlu": "Döveroğlu",
    "Pizza \ufffd\ufffdl Forno": "Pizza İl Forno",
    "Emirgan S\ufffd_ti\ufffd\ufffd": "Emirgan Sütiş",
    "Leman K\ufffd_lt\ufffd_r": "Leman Kültür",
    "Dem Karak\ufffd_y": "Dem Karaköy",
    "Karak\ufffd_y G\ufffd_ll\ufffd_o\ufffd\ufffdlu": "Karaköy Güllüoğlu",
    "Ceviz A\ufffd\ufffdac۱": "Ceviz Ağacı",
    "A���k Kahve": "Aşık Kahve",
}

# These five distinct strings are too damaged to reconstruct without guessing.
# Their six affected rows receive a neutral, ID-based display label.
RESTAURANT_NAME_UNRESOLVED: frozenset[str] = frozenset({
    "bu\ufffd\ufffdno",
    "West\ufffd\ufffdross",
    "Chhalava - \ufffd__Lava",
    "They\ufffd_\ufffd\ufffd\ufffd\ufffd",
    "KBC\ufffd_",
})

# Friendly aliases mapping to exact cleaned dataset Currency_Clean labels
CURRENCY_ALIASES: dict[str, str] = {
    "indian rupees(rs.)": "Indian Rupees(Rs.)",
    "inr": "Indian Rupees(Rs.)",
    "rs": "Indian Rupees(Rs.)",
    "rs.": "Indian Rupees(Rs.)",
    "rupee": "Indian Rupees(Rs.)",
    "rupees": "Indian Rupees(Rs.)",
    "dollar($)": "Dollar($)",
    "usd": "Dollar($)",
    "cad": "Dollar($)",
    "aud": "Dollar($)",
    "sgd": "Dollar($)",
    "dollar": "Dollar($)",
    "$": "Dollar($)",
    "pounds(£)": "Pounds(£)",
    "gbp": "Pounds(£)",
    "pounds": "Pounds(£)",
    "pound": "Pounds(£)",
    "£": "Pounds(£)",
    "emirati diram(aed)": "Emirati Diram(AED)",
    "aed": "Emirati Diram(AED)",
    "dirham": "Emirati Diram(AED)",
    "brazilian real(r$)": "Brazilian Real(R$)",
    "brl": "Brazilian Real(R$)",
    "r$": "Brazilian Real(R$)",
    "indonesian rupiah(idr)": "Indonesian Rupiah(IDR)",
    "idr": "Indonesian Rupiah(IDR)",
    "rupiah": "Indonesian Rupiah(IDR)",
    "newzealand($)": "NewZealand($)",
    "nzd": "NewZealand($)",
    "new zealand($)": "NewZealand($)",
    "botswana pula(p)": "Botswana Pula(P)",
    "bwp": "Botswana Pula(P)",
    "pula": "Botswana Pula(P)",
    "qatari rial(qr)": "Qatari Rial(QR)",
    "qar": "Qatari Rial(QR)",
    "qr": "Qatari Rial(QR)",
    "rand(r)": "Rand(R)",
    "zar": "Rand(R)",
    "rand": "Rand(R)",
    "sri lankan rupee(lkr)": "Sri Lankan Rupee(LKR)",
    "lkr": "Sri Lankan Rupee(LKR)",
    "turkish lira(tl)": "Turkish Lira(TL)",
    "try": "Turkish Lira(TL)",
    "tl": "Turkish Lira(TL)",
}

# Small verified spelling alias dictionary for documented heuristic chain unification
_BRAND_ALIAS_MAP: dict[str, str] = {
    "baskin robbin": "baskin robbins",
    "giani di hatti": "giani",
}

DEFAULT_CRITERION_WEIGHTS: dict[str, float] = {
    "cuisine": 0.40,
    "price": 0.18,
    "service": 0.12,
    "location": 0.12,
    "quality": 0.18,
}

RANKING_STRATEGIES: dict[str, str] = {
    "popularity": "bayesian_quality_popularity_baseline",
    "simple_tfidf": "cuisine_tfidf_only_baseline",
    "sklearn": "weighted_multi_criteria_cosine",
    "pytorch": "denoising_latent_cosine_with_quality",
    "keras": "multitask_latent_plus_quality_and_price_heads",
}

RECOMMENDATION_OUTPUT_COLUMNS: list[str] = [
    "Rank",
    "Restaurant ID",
    "Restaurant Name",
    "City",
    "Country_Name",
    "Cuisines",
    "Price range",
    "Average Cost for two",
    "Cost_Imputed",
    "Cost_Was_Zero",
    "Cost_Source",
    "Currency",
    "Has Table booking",
    "Has Online delivery",
    "Aggregate rating",
    "Rating text",
    "Votes",
    "Bayesian_Rating",
    "Coords_Is_Imputed",
    "Match_Score",
]


def compute_file_sha256(path: str | Path) -> str:
    """Compute hex SHA-256 checksum for a dataset or artifact file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_dataset_path(path: str | Path | None = None) -> Path:
    """Locate the restaurant dataset CSV gracefully across local or Colab paths."""
    candidates: list[Path] = []
    if path is not None:
        candidates.append(Path(path))
    candidates.extend([
        Path("Dataset .csv"),
        Path("Dataset.csv"),
        Path("dataset.csv"),
        Path("/content/Dataset .csv"),
        Path("/content/Dataset.csv"),
    ])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Could not locate dataset CSV. Tried: " + ", ".join(str(c) for c in candidates)
    )


def resolve_currency_name(currency: str | None) -> str | None:
    """Resolve user-supplied currency names or ISO codes to Currency_Clean values."""
    if currency is None:
        return None
    key = str(currency).strip().lower()
    if not key:
        return None
    if key in CURRENCY_ALIASES:
        return CURRENCY_ALIASES[key]
    known = sorted(set(CURRENCY_ALIASES.values()))
    raise ValueError(
        f"Unrecognized budget_currency '{currency}'. Supported currencies: {known}"
    )


def extract_canonical_brand(name: str) -> str:
    """Heuristic brand canonicalizer for diversity deduplication.

    Note: Dataset .csv does not include an official parent Brand_ID column.
    This heuristic normalizes punctuation/possessives, strips trailing venue markers
    (after ' - ', '@', '('), removes outlet-type suffixes ('delivery', 'express',
    'outlet', 'branch', 'kiosk', 'takeaway'), and applies small verified alias rules
    (e.g., 'Giani's' -> 'giani', 'Pizza Hut Delivery' -> 'pizza hut').
    """
    s = str(name or "").strip().lower()
    if not s:
        return "unknown"
    s = s.replace("’", "'").replace("‘", "'").replace("–", "-").replace("—", "-")
    # Unify known AB's / Absolute Barbecues variants before generic branch stripping.
    alias_candidate = re.sub(r"'s\b", "", s)
    alias_candidate = re.sub(r"[^a-z0-9]+", " ", alias_candidate).strip()
    if re.match(r"^ab absolute barbecues(?:\s|$)", alias_candidate):
        return "absolute barbecues"
    # Strip trailing hotel/location branch tags while preserving @-prefixed names like @Mango
    s = re.sub(r"\s+-\s+.*$", "", s)
    if not s.startswith("@"):
        s = re.sub(r"\s+@.*$", "", s)
    s = re.sub(r"\s*\([^)]*\)\s*$", "", s)
    # Remove English possessive endings before stripping non-alphanumerics
    s = re.sub(r"'s\b", "", s)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    # Strip trailing outlet modifiers when at least 2 core brand words precede them
    tokens = s.split()
    while len(tokens) >= 3 and tokens[-1] in {"delivery", "express", "outlet", "branch", "kiosk", "takeaway"}:
        tokens.pop()
    canonical = " ".join(tokens) if tokens else s
    return _BRAND_ALIAS_MAP.get(canonical, canonical)


def _clean_cuisine_string(value: Any) -> str:
    """Normalize a comma-separated cuisine string and fix encoding artifacts."""
    if pd.isna(value) or not str(value).strip():
        return "Unspecified"
    parts = [p.strip() for p in str(value).split(",") if p.strip()]
    cleaned = [CUISINE_FIXES.get(p, p).replace("\ufffd", "") for p in parts]
    return ", ".join(cleaned) if cleaned else "Unspecified"


def repair_restaurant_names(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Repair known lossy-encoding names while preserving source values.

    Unknown damaged names are displayed as Restaurant listing #<id> rather
    than inventing a spelling. The original value remains in
    Restaurant_Name_Raw for auditability.
    """
    out = df.copy()
    if "Restaurant_Name_Raw" not in out.columns:
        out["Restaurant_Name_Raw"] = out["Restaurant Name"].astype(str)

    raw = out["Restaurant_Name_Raw"].astype(str)
    normalized = raw.str.strip()
    damaged = normalized.str.contains("\ufffd", regex=False)
    repaired = normalized.map(RESTAURANT_NAME_FIXES)
    resolved = damaged & repaired.notna()
    unresolved = damaged & repaired.isna()

    out["Restaurant Name"] = normalized
    out.loc[resolved, "Restaurant Name"] = repaired.loc[resolved]
    if unresolved.any():
        ids = out.loc[unresolved, "Restaurant ID"].astype(str)
        out.loc[unresolved, "Restaurant Name"] = "Restaurant listing #" + ids

    status = pd.Series("clean", index=out.index, dtype="object")
    status.loc[resolved] = "repaired"
    status.loc[unresolved] = "unresolved_fallback"
    out["Restaurant_Name_Encoding_Status"] = status

    audit = {
        "restaurant_name_encoding_affected_rows": int(damaged.sum()),
        "restaurant_name_encoding_affected_unique_values": int(normalized.loc[damaged].nunique()),
        "restaurant_name_encoding_repaired_rows": int(resolved.sum()),
        "restaurant_name_encoding_unresolved_rows": int(unresolved.sum()),
        "restaurant_name_encoding_unresolved_unique_values": int(normalized.loc[unresolved].nunique()),
        "restaurant_name_encoding_mapping_version": "1.0",
    }
    return out, audit


def _split_cuisines(text: str) -> list[str]:
    """Tokenizer for exact cuisine phrases (preserves multi-word tags)."""
    return [token.strip().lower() for token in str(text).split(",") if token.strip()]


def clean_restaurants_deterministic(
    df_raw: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Stage 1 Preprocessing: Deterministic row-level cleaning with ZERO global statistics.

    Performs string/UTF-8 repairs, explicit missingness and anomaly flags (explicitly
    separating both-zero vs. single-zero GPS records), cuisine parsing, binary flags,
    canonical brand normalization, and fixed-range Price_Norm without learning any
    medians, means, standard deviations, percentiles, centroids, or priors from the data.
    """
    df = df_raw.copy().reset_index(drop=True)
    n_rows = len(df)
    exact_dups = int(df.duplicated().sum())
    id_dups = int(df["Restaurant ID"].duplicated().sum())

    df, name_encoding_audit = repair_restaurant_names(df)

    for col in ["Restaurant Name", "City", "Address", "Locality", "Locality Verbose", "Currency"]:
        df[col] = df[col].astype(str).str.strip()

    df["City_Clean"] = df["City"].replace(CITY_FIXES).str.replace("\ufffd", "", regex=False)
    df["Currency_Clean"] = df["Currency"].replace(CURRENCY_FIXES)
    df["Country_Name"] = df["Country Code"].map(COUNTRY_CODE_MAP).fillna("Other")
    # Source labels are not globally unique monetary units (e.g. Dollar($)).
    # Keep learned cost distributions country-scoped; never infer FX rates.
    df["Currency_Partition"] = (
        df["Country Code"].astype(int).astype(str) + "::" + df["Currency_Clean"].astype(str)
    )

    # Explicit missingness and implicit-zero anomaly flags
    df["Cuisines_Missing"] = df["Cuisines"].isna().astype(int)
    df["Is_Rated"] = (df["Aggregate rating"] > 0).astype(int)
    df["Cost_Was_Zero"] = (df["Average Cost for two"] <= 0).astype(int)

    lat_zero = df["Latitude"] == 0
    lon_zero = df["Longitude"] == 0
    df["Coords_Both_Zero"] = (lat_zero & lon_zero).astype(int)
    df["Coords_Partial_Zero"] = (lat_zero ^ lon_zero).astype(int)
    df["Coords_Any_Zero"] = (lat_zero | lon_zero).astype(int)
    df["Coords_Valid"] = (~(lat_zero | lon_zero)).astype(int)

    # Preserve 9 unlabelled-cuisine US rows instead of dropping
    df["Cuisines_Clean"] = df["Cuisines"].apply(_clean_cuisine_string)
    df["Cuisine_List"] = df["Cuisines_Clean"].apply(lambda s: [c.strip() for c in s.split(",") if c.strip()])
    df["Primary_Cuisine"] = df["Cuisine_List"].apply(lambda lst: lst[0])
    df["Cuisine_Count"] = df["Cuisine_List"].apply(len)

    # Binary service options & heuristic canonical brand key
    df["Table_Booking_Bin"] = (df["Has Table booking"].str.strip().str.lower() == "yes").astype(float)
    df["Online_Delivery_Bin"] = (df["Has Online delivery"].str.strip().str.lower() == "yes").astype(float)
    brand_source = df["Restaurant Name"].where(
        df["Restaurant_Name_Encoding_Status"] != "unresolved_fallback",
        df["Restaurant_Name_Raw"],
    )
    df["Canonical_Brand"] = brand_source.apply(extract_canonical_brand)
    df["Normalized_Brand"] = df["Canonical_Brand"]

    # Price range has fixed known ordinal scale 1..4 -> deterministic [0, 1] normalization
    df["Price_Norm"] = np.clip((df["Price range"].astype(float) - 1.0) / 3.0, 0.0, 1.0)

    constant_cols = [col for col in df_raw.columns if df_raw[col].nunique(dropna=False) <= 1]

    audit: dict[str, Any] = {
        "n_rows": n_rows,
        "n_raw_cols": int(df_raw.shape[1]),
        **name_encoding_audit,
        "exact_duplicates": exact_dups,
        "duplicate_ids": id_dups,
        "repeated_name_rows": int(df["Restaurant Name"].duplicated().sum()),
        "missing_cuisines_imputed": int(df["Cuisines_Missing"].sum()),
        "zero_rating_unrated_count": int((df["Is_Rated"] == 0).sum()),
        "zero_cost_imputed": int(df["Cost_Was_Zero"].sum()),
        "coords_both_zero_count": int(df["Coords_Both_Zero"].sum()),
        "coords_partial_zero_count": int(df["Coords_Partial_Zero"].sum()),
        "coords_any_zero_count": int(df["Coords_Any_Zero"].sum()),
        "coords_valid_count": int(df["Coords_Valid"].sum()),
        "constant_columns_excluded": constant_cols,
        "unique_cuisines": int(df["Cuisine_List"].explode().nunique()),
        "unique_cities": int(df["City_Clean"].nunique()),
        "unique_countries": int(df["Country Code"].nunique()),
        "unique_currencies": int(df["Currency_Clean"].nunique()),
        "unique_canonical_brands": int(df["Canonical_Brand"].nunique()),
    }
    return df, audit


class StatisticalPreprocessor:
    """Stage 2 Preprocessing: Fit corpus statistics STRICTLY on training data.

    Learns non-zero cost medians, training valid-coordinate centroids (for macro city-level
    fallback only—never claimed as street-level GPS), currency log-cost z-score parameters
    and frozen training ECDFs for Cost_Percentile, Bayesian rating priors (C, m), and
    quality normalization bounds exclusively from df_train.
    """

    def __init__(self, prior_m_override: float | None = None) -> None:
        self.prior_m_override = prior_m_override
        self.group_cost_medians_: dict[tuple[int, int], float] = {}
        self.country_cost_medians_: dict[int, float] = {}
        self.global_cost_median_: float = 1.0
        self.city_geo_: dict[str, dict[str, float]] = {}
        self.country_geo_: dict[int, dict[str, float]] = {}
        self.global_geo_: dict[str, float] = {"Latitude": 0.0, "Longitude": 0.0}
        self.currency_log_stats_: dict[str, tuple[float, float]] = {}
        self.currency_sorted_costs_: dict[str, np.ndarray] = {}
        self.price_tier_pct_medians_: dict[int, float] = {}
        self.currency_tier_pct_medians_: dict[tuple[str, int], float] = {}
        self.rated_mean_: float = 3.5
        self.vote_prior_m_: float = 50.0
        self.bayes_min_: float = 1.0
        self.bayes_max_: float = 5.0
        self.log_votes_max_: float = 1.0
        self.is_fitted_: bool = False

    def fit(self, df_train_det: pd.DataFrame) -> "StatisticalPreprocessor":
        """Learn all statistical imputation, normalization, and credibility parameters on df_train."""
        pos_costs = df_train_det[df_train_det["Average Cost for two"] > 0]
        if len(pos_costs) == 0:
            raise ValueError("Training split must contain positive cost records.")

        self.group_cost_medians_ = {
            (int(k[0]), int(k[1])): float(v)
            for k, v in pos_costs.groupby(["Country Code", "Price range"])["Average Cost for two"].median().items()
        }
        self.country_cost_medians_ = {
            int(k): float(v)
            for k, v in pos_costs.groupby("Country Code")["Average Cost for two"].median().items()
        }
        self.global_cost_median_ = float(pos_costs["Average Cost for two"].median())

        # Compute valid geographic centroids ONLY from valid training coordinates
        valid_geo = df_train_det[df_train_det["Coords_Valid"] == 1]
        self.city_geo_ = valid_geo.groupby("City_Clean")[["Latitude", "Longitude"]].median().to_dict("index")
        self.country_geo_ = {
            int(k): v
            for k, v in valid_geo.groupby("Country Code")[["Latitude", "Longitude"]].median().to_dict("index").items()
        }
        if len(valid_geo) > 0:
            self.global_geo_ = {
                "Latitude": float(valid_geo["Latitude"].median()),
                "Longitude": float(valid_geo["Longitude"].median()),
            }

        # Apply cost imputation on train to learn currency distributions without validation leakage
        df_tmp = self._apply_cost_and_geo(df_train_det.copy())
        df_tmp["Log_Cost"] = np.log1p(df_tmp["Cost_Imputed"])

        self.currency_log_stats_ = {}
        self.currency_sorted_costs_ = {}
        for cur, grp in df_tmp.groupby("Currency_Partition"):
            arr_log = grp["Log_Cost"].to_numpy(dtype=float)
            self.currency_log_stats_[str(cur)] = (float(np.mean(arr_log)), float(np.std(arr_log, ddof=1) if len(arr_log) > 1 else 0.0))
            self.currency_sorted_costs_[str(cur)] = np.sort(grp["Cost_Imputed"].to_numpy(dtype=float))

        # Compute training percentiles using frozen training ECDF
        df_tmp["Cost_Percentile"] = self._compute_ecdf_percentiles(df_tmp)
        self.price_tier_pct_medians_ = {
            int(tier): float(val)
            for tier, val in df_tmp.groupby("Price range")["Cost_Percentile"].median().items()
        }
        self.currency_tier_pct_medians_ = {
            (str(k[0]), int(k[1])): float(v)
            for k, v in df_tmp.groupby(["Currency_Partition", "Price range"])["Cost_Percentile"].median().items()
        }

        # Bayesian credibility rating prior (computed exclusively from training rated rows)
        rated_mask = df_tmp["Is_Rated"] == 1
        if rated_mask.any():
            self.rated_mean_ = float(df_tmp.loc[rated_mask, "Aggregate rating"].mean())
            learned_m = float(df_tmp.loc[rated_mask, "Votes"].median())
        else:
            self.rated_mean_ = 3.5
            learned_m = 50.0

        self.vote_prior_m_ = float(self.prior_m_override) if self.prior_m_override is not None else learned_m
        effective = np.where(rated_mask, df_tmp["Aggregate rating"].to_numpy(dtype=float), self.rated_mean_)
        v = df_tmp["Votes"].to_numpy(dtype=float)
        bayes = (v / (v + self.vote_prior_m_)) * effective + (self.vote_prior_m_ / (v + self.vote_prior_m_)) * self.rated_mean_
        self.bayes_min_ = float(np.min(bayes))
        self.bayes_max_ = float(np.max(bayes))
        self.log_votes_max_ = float(np.max(np.log1p(v)))

        self.is_fitted_ = True
        return self

    def _apply_cost_and_geo(self, df: pd.DataFrame) -> pd.DataFrame:
        costs = df["Average Cost for two"].to_numpy(dtype=float)
        ccs = df["Country Code"].to_numpy(dtype=int)
        prs = df["Price range"].to_numpy(dtype=int)
        imputed_costs = np.empty(len(df), dtype=float)
        for i in range(len(df)):
            if costs[i] > 0:
                imputed_costs[i] = costs[i]
            else:
                key = (int(ccs[i]), int(prs[i]))
                imputed_costs[i] = self.group_cost_medians_.get(
                    key, self.country_cost_medians_.get(int(ccs[i]), self.global_cost_median_)
                )
        df["Cost_Imputed"] = imputed_costs

        # Macro city-centroid GPS imputation ONLY for missing/zero-affected coordinates
        df["Latitude_Clean"] = df["Latitude"].astype(float)
        df["Longitude_Clean"] = df["Longitude"].astype(float)
        df["Coords_Is_Imputed"] = (df["Coords_Valid"] == 0).astype(int)
        for idx in df.index[df["Coords_Valid"] == 0]:
            city = str(df.at[idx, "City_Clean"])
            cc = int(df.at[idx, "Country Code"])
            coords = self.city_geo_.get(city) or self.country_geo_.get(cc) or self.global_geo_
            df.at[idx, "Latitude_Clean"] = float(coords["Latitude"])
            df.at[idx, "Longitude_Clean"] = float(coords["Longitude"])
        return df

    def _compute_ecdf_percentiles(self, df: pd.DataFrame) -> np.ndarray:
        """Evaluate within-currency ECDF percentiles against frozen training costs."""
        pcts = np.full(len(df), 0.5, dtype=float)
        costs = df["Cost_Imputed"].to_numpy(dtype=float)
        curs = df["Currency_Partition"].astype(str).to_numpy()
        for cur in np.unique(curs):
            ref = self.currency_sorted_costs_.get(cur)
            if ref is None or len(ref) == 0:
                continue
            mask = curs == cur
            left = np.searchsorted(ref, costs[mask], side="left")
            right = np.searchsorted(ref, costs[mask], side="right")
            # Mid-rank empirical CDF mapped cleanly into (0, 1]
            pcts[mask] = np.clip((left + right) / (2.0 * len(ref)), 0.01, 1.0)
        return pcts

    def transform(self, df_det: pd.DataFrame) -> pd.DataFrame:
        """Transform a cleaned split using strictly frozen training statistics."""
        if not self.is_fitted_:
            raise RuntimeError("StatisticalPreprocessor must be fitted on training data before transform().")

        df = self._apply_cost_and_geo(df_det.copy())
        df["Log_Cost"] = np.log1p(df["Cost_Imputed"])

        z_vals = np.zeros(len(df), dtype=float)
        log_c = df["Log_Cost"].to_numpy(dtype=float)
        curs = df["Currency_Partition"].astype(str).to_numpy()
        for i in range(len(df)):
            mean_l, std_l = self.currency_log_stats_.get(curs[i], (0.0, 0.0))
            if std_l > 1e-8:
                z_vals[i] = (log_c[i] - mean_l) / std_l
        df["Cost_Within_Currency_Z"] = z_vals
        df["Cost_Percentile"] = self._compute_ecdf_percentiles(df)

        # Effective_Rating explicitly marks unrated items as imputed with the neutral prior C
        rated_mask = df["Is_Rated"] == 1
        df["Effective_Rating"] = np.where(rated_mask, df["Aggregate rating"].to_numpy(dtype=float), self.rated_mean_)
        v = df["Votes"].to_numpy(dtype=float)
        df["Bayesian_Rating"] = (v / (v + self.vote_prior_m_)) * df["Effective_Rating"] + (
            self.vote_prior_m_ / (v + self.vote_prior_m_)
        ) * self.rated_mean_
        df["Log_Votes"] = np.log1p(v)

        norm_bayes = np.clip(
            (df["Bayesian_Rating"] - self.bayes_min_) / max(self.bayes_max_ - self.bayes_min_, 1e-8),
            0.0,
            1.0,
        )
        norm_votes = np.clip(df["Log_Votes"] / max(self.log_votes_max_, 1e-8), 0.0, 1.0)
        df["Quality_Score"] = 0.80 * norm_bayes + 0.20 * norm_votes
        return df

    def fit_transform(self, df_train_det: pd.DataFrame) -> pd.DataFrame:
        self.fit(df_train_det)
        return self.transform(df_train_det)

    def lookup_cost_percentile(self, cost: float, currency: str, country_code: int) -> float:
        """Map an explicit monetary max_cost in `currency` onto the training percentile scale."""
        ref = self.currency_sorted_costs_.get(f"{int(country_code)}::{currency}")
        if ref is None or len(ref) == 0:
            return 0.5
        rank = float(np.searchsorted(ref, cost, side="right")) / float(len(ref))
        return float(np.clip(rank, 0.01, 1.0))


def preprocess_restaurants(
    df_raw: pd.DataFrame,
    fit_indices: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Convenience two-stage wrapper returning cleaned + transformed DataFrame and audit dict.

    If `fit_indices` is supplied, StatisticalPreprocessor is fitted strictly on `fit_indices`
    and applied to the full table. Modeling code should prefer calling
    `clean_restaurants_deterministic` -> `train_test_split` -> `StatisticalPreprocessor.fit(train)`.
    """
    df_det, audit = clean_restaurants_deterministic(df_raw)
    stat_prep = StatisticalPreprocessor()
    fit_df = df_det.iloc[fit_indices] if fit_indices is not None else df_det
    stat_prep.fit(fit_df)
    df_out = stat_prep.transform(df_det)
    audit["rated_mean"] = stat_prep.rated_mean_
    audit["vote_prior_m"] = stat_prep.vote_prior_m_
    return df_out, audit


def _normalize_bool_pref(val: bool | str | None, field_name: str = "boolean preference") -> float | None:
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)):
        return 1.0 if bool(val) else 0.0
    s = str(val).strip().lower()
    if s in {"yes", "true", "1", "y"}:
        return 1.0
    if s in {"no", "false", "0", "n"}:
        return 0.0
    raise ValueError(f"Invalid value '{val}' for {field_name}. Expected bool, 'yes'/'no', or None.")


def _parse_cuisine_pref(cuisines: list[str] | str | None) -> list[str]:
    if cuisines is None:
        return []
    if isinstance(cuisines, str):
        parsed = [c.strip() for c in cuisines.split(",") if c.strip()]
    elif isinstance(cuisines, (list, tuple, set)):
        parsed = [str(c).strip() for c in cuisines if str(c).strip()]
    else:
        raise ValueError("cuisines must be a string, sequence of strings, or None.")
    return parsed


def _mean_price_pref(price_range: int | list[int] | None) -> float | None:
    if price_range is None:
        return None
    if isinstance(price_range, (list, tuple, set)):
        vals = [float(p) for p in price_range]
        return float(np.mean(vals)) if vals else None
    return float(price_range)


@dataclass
class UserPreferences:
    """Validated user criteria for content-based restaurant recommendation.

    Notes:
    - `weights` configures the Scikit-Learn weighted multi-criteria scorer (`model="sklearn"`).
      Other engines (`popularity`, `simple_tfidf`, `pytorch`, `keras`) use distinct fixed
      scoring strategies rather than dynamic `weights` interpolation.
    - When `max_cost` is provided, restaurants with missing original prices (`Cost_Was_Zero == 1`)
      are excluded by default unless `allow_estimated_cost=True` is explicitly enabled.
    """

    cuisines: list[str] | str | None = None
    price_range: int | list[int] | None = None
    max_cost: float | None = None
    budget_currency: str | None = None
    allow_estimated_cost: bool = False
    city: str | None = None
    country_code: int | None = None
    online_delivery: bool | str | None = None
    table_booking: bool | str | None = None
    min_rating: float = 0.0
    strict_city: bool = False
    strict_country: bool = False
    strict_services: bool = False
    diverse_brands: bool = True
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_CRITERION_WEIGHTS))

    def __post_init__(self) -> None:
        validate_preferences(self)


def validate_preferences(prefs: UserPreferences) -> None:
    """Strict input validation preventing silent misconfigurations across criteria."""
    for bool_attr in ("allow_estimated_cost", "strict_city", "strict_country", "strict_services", "diverse_brands"):
        val = getattr(prefs, bool_attr)
        if not isinstance(val, (bool, np.bool_)):
            raise ValueError(f"{bool_attr} must be a strict boolean, got {type(val).__name__}: {val!r}.")

    # Validate price_range
    if prefs.price_range is not None:
        items = (
            list(prefs.price_range)
            if isinstance(prefs.price_range, (list, tuple, set))
            else [prefs.price_range]
        )
        if len(items) == 0:
            raise ValueError("price_range sequence cannot be empty.")
        for p in items:
            if isinstance(p, bool) or not isinstance(p, (int, np.integer)) or not (1 <= int(p) <= 4):
                raise ValueError(f"Invalid price_range '{p}'. Allowed values are integers 1, 2, 3, or 4.")

    # Validate min_rating
    if not isinstance(prefs.min_rating, (int, float, np.number)) or math.isnan(float(prefs.min_rating)):
        raise ValueError("min_rating must be a valid number between 0.0 and 5.0.")
    if not (0.0 <= float(prefs.min_rating) <= 5.0):
        raise ValueError(f"min_rating={prefs.min_rating} out of valid range [0.0, 5.0].")

    # Validate monetary budget + explicit currency/country requirement
    if prefs.max_cost is not None:
        if (
            isinstance(prefs.max_cost, bool)
            or not isinstance(prefs.max_cost, (int, float, np.number))
            or not math.isfinite(float(prefs.max_cost))
            or float(prefs.max_cost) <= 0
        ):
            raise ValueError(f"max_cost must be a finite positive number, got {prefs.max_cost}.")
        if prefs.budget_currency is None and prefs.country_code is None:
            raise ValueError(
                "Monetary max_cost requires country_code, optionally with budget_currency; "
                "a currency label alone cannot identify a unique monetary unit."
            )
    if prefs.budget_currency is not None:
        raw_currency = str(prefs.budget_currency).strip().lower()
        iso_country_codes = {"aud": 14, "cad": 37, "sgd": 184, "usd": 216}
        expected_country = iso_country_codes.get(raw_currency)
        if expected_country is not None and prefs.country_code != expected_country:
            raise ValueError(
                f"ISO currency code {raw_currency.upper()} requires country_code "
                f"{expected_country}; the dataset's Dollar($) label is ambiguous."
            )
        prefs.budget_currency = resolve_currency_name(prefs.budget_currency)
        if prefs.country_code is None:
            raise ValueError("budget_currency requires country_code; currency labels are not globally unique.")

    # Validate service flags
    _normalize_bool_pref(prefs.online_delivery, "online_delivery")
    _normalize_bool_pref(prefs.table_booking, "table_booking")

    # Validate country_code
    if prefs.country_code is not None and (isinstance(prefs.country_code, bool) or not isinstance(prefs.country_code, (int, np.integer))):
        raise ValueError(f"country_code must be an integer, got {prefs.country_code}.")
    if prefs.country_code is not None and int(prefs.country_code) not in COUNTRY_CODE_MAP:
        raise ValueError(
            f"Unsupported country_code {prefs.country_code}. Supported dataset codes: {sorted(COUNTRY_CODE_MAP)}."
        )

    # Source audit: code 162 maps to the Philippines, but all 22 source rows
    # carry the label Botswana Pula(P). Until authoritative provenance resolves
    # this conflict, do not claim that a numeric max_cost is denominated correctly.
    if prefs.max_cost is not None and prefs.country_code == 162:
        raise ValueError(
            "Monetary budget filtering is disabled for country_code=162: "
            "the country map identifies the Philippines but the source catalog "
            "labels all 22 records as Botswana Pula(P). Verify the source currency "
            "from an authoritative source before enabling budgets for this market."
        )

    if prefs.city is not None:
        if not isinstance(prefs.city, str):
            raise ValueError(f"city must be a string or None, got {type(prefs.city).__name__}.")
        prefs.city = prefs.city.strip()
        if not prefs.city:
            raise ValueError("city must be a non-empty string or None.")
    if prefs.strict_city and prefs.city is None:
        raise ValueError("strict_city=True requires a city.")
    if prefs.strict_country and prefs.country_code is None:
        raise ValueError("strict_country=True requires country_code.")

    # Validate weights
    if not isinstance(prefs.weights, dict) or len(prefs.weights) == 0:
        raise ValueError("weights must be a non-empty dictionary.")
    allowed_keys = {"cuisine", "price", "service", "location", "quality"}
    unknown = set(prefs.weights.keys()) - allowed_keys
    if unknown:
        raise ValueError(f"Unknown weight keys: {sorted(unknown)}. Allowed keys: {sorted(allowed_keys)}.")
    total_w = 0.0
    for k, v in prefs.weights.items():
        if not isinstance(v, (int, float, np.number)) or not math.isfinite(float(v)) or float(v) < 0:
            raise ValueError(f"Weight '{k}' must be a finite non-negative float, got {v}.")
        total_w += float(v)
    if total_w <= 0.0:
        raise ValueError("Sum of criterion weights must be strictly positive.")

    # Validate cuisines format
    _parse_cuisine_pref(prefs.cuisines)


class ContentFeatureSpace:
    """Encodes restaurant records & partial preference queries into a shared feature space.

    Encodes ALL training cities meeting `min_city_freq` (default 1: full training city
    coverage instead of a 40-city cutoff) and calibrates query price percentiles from
    learned training tier medians / currency ECDFs.
    """

    def __init__(self, min_city_freq: int = 1) -> None:
        self.min_city_freq = min_city_freq
        self.known_cities_: set[str] = set()
        self.city_lower_map_: dict[str, str] = {}
        self.city_country_map_: dict[str, str] = {}
        self.exact_tfidf = TfidfVectorizer(
            tokenizer=_split_cuisines,
            token_pattern=None,
            lowercase=True,
        )
        self.word_tfidf = TfidfVectorizer(
            ngram_range=(1, 2),
            lowercase=True,
            max_features=220,
        )
        self.loc_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.num_scaler = MinMaxScaler()
        self.price_tier_pct_: dict[int, float] = {}
        self.currency_tier_pct_: dict[tuple[str, int], float] = {}
        self.stat_prep_: StatisticalPreprocessor | None = None
        self.slices_: dict[str, slice] = {}
        self.n_features_: int = 0

    def _group_city(self, cities: pd.Series) -> pd.Series:
        return cities.where(cities.isin(self.known_cities_), "Other_City")

    def fit(
        self,
        df_train: pd.DataFrame,
        stat_prep: StatisticalPreprocessor | None = None,
    ) -> "ContentFeatureSpace":
        """Fit encoders strictly on training data."""
        self.stat_prep_ = stat_prep
        counts = df_train["City_Clean"].value_counts()
        self.known_cities_ = set(counts[counts >= self.min_city_freq].index)
        self.city_lower_map_ = {str(c).lower(): str(c) for c in self.known_cities_}
        lower_cities = df_train["City_Clean"].astype(str).str.lower()
        city_to_codes = df_train.assign(_city_lower=lower_cities).groupby("_city_lower")["Country Code"].unique()
        self.city_country_map_ = {
            str(city_lower): str(int(codes[0]))
            for city_lower, codes in city_to_codes.items()
            if len(codes) == 1
        }

        self.exact_tfidf.fit(df_train["Cuisines_Clean"])
        self.word_tfidf.fit(df_train["Cuisines_Clean"])

        loc_df = pd.DataFrame({
            "City_Grp": self._group_city(df_train["City_Clean"]).astype(str),
            "Country_Code": df_train["Country Code"].astype(str),
        })
        self.loc_encoder.fit(loc_df)
        self.num_scaler.fit(df_train[["Price_Norm", "Cost_Percentile"]])

        self.price_tier_pct_ = {
            int(k): float(v)
            for k, v in df_train.groupby("Price range")["Cost_Percentile"].median().items()
        }
        self.currency_tier_pct_ = {
            (str(k[0]), int(k[1])): float(v)
            for k, v in df_train.groupby(["Currency_Partition", "Price range"])["Cost_Percentile"].median().items()
        }

        d_exact = len(self.exact_tfidf.get_feature_names_out())
        d_word = len(self.word_tfidf.get_feature_names_out())
        d_loc = len(self.loc_encoder.get_feature_names_out())

        offset = 0
        self.slices_ = {}
        for name, dim in [
            ("cuisine_exact", d_exact),
            ("cuisine_word", d_word),
            ("price", 2),
            ("service", 2),
            ("location", d_loc),
        ]:
            self.slices_[name] = slice(offset, offset + dim)
            offset += dim
        self.n_features_ = offset
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform preprocessed dataframe into unified feature matrix."""
        x_exact = self.exact_tfidf.transform(df["Cuisines_Clean"]).toarray().astype(np.float32)
        x_word = self.word_tfidf.transform(df["Cuisines_Clean"]).toarray().astype(np.float32)
        x_price = np.clip(self.num_scaler.transform(df[["Price_Norm", "Cost_Percentile"]]), 0.0, 1.0).astype(np.float32)
        x_service = df[["Table_Booking_Bin", "Online_Delivery_Bin"]].to_numpy(dtype=np.float32)

        loc_df = pd.DataFrame({
            "City_Grp": self._group_city(df["City_Clean"]).astype(str),
            "Country_Code": df["Country Code"].astype(str),
        })
        x_loc = self.loc_encoder.transform(loc_df).astype(np.float32) / np.sqrt(2.0)
        return np.hstack([x_exact, 0.35 * x_word, x_price, x_service, x_loc]).astype(np.float32)

    def fit_transform(
        self,
        df_train: pd.DataFrame,
        stat_prep: StatisticalPreprocessor | None = None,
    ) -> np.ndarray:
        self.fit(df_train, stat_prep=stat_prep)
        return self.transform(df_train)

    def _resolve_currency_for_targets(self, prefs: UserPreferences) -> str | None:
        """Resolve source currency label explicitly or uniquely from country_code statistics."""
        if prefs.budget_currency:
            return prefs.budget_currency
        if prefs.country_code is None or self.stat_prep_ is None:
            return None
        prefix = f"{int(prefs.country_code)}::"
        matches = [
            key.split("::", 1)[1]
            for key in self.stat_prep_.currency_sorted_costs_
            if key.startswith(prefix)
        ]
        return matches[0] if len(matches) == 1 else None

    def resolve_price_targets(self, prefs: UserPreferences) -> tuple[float | None, float | None]:
        """Resolve calibrated (target_price_tier, target_cost_percentile) from training data."""
        target_price = _mean_price_pref(prefs.price_range)
        target_pct: float | None = None
        resolved_currency = self._resolve_currency_for_targets(prefs)
        partition = (
            f"{int(prefs.country_code)}::{resolved_currency}"
            if resolved_currency and prefs.country_code is not None
            else None
        )

        if prefs.max_cost is not None and resolved_currency and self.stat_prep_ is not None:
            # Target an affordable cost percentile around 80% of user's ceiling in that currency
            ceiling_pct = self.stat_prep_.lookup_cost_percentile(
                float(prefs.max_cost), resolved_currency, int(prefs.country_code)
            )
            target_pct = float(np.clip(0.80 * ceiling_pct, 0.02, 1.0))

        def _pct_for_tier(tier: int) -> float:
            if partition and (partition, tier) in self.currency_tier_pct_:
                return self.currency_tier_pct_[(partition, tier)]
            return self.price_tier_pct_.get(tier, float((tier - 0.5) / 4.0))

        if target_price is not None:
            low_t = int(np.clip(math.floor(target_price), 1, 4))
            high_t = int(np.clip(math.ceil(target_price), 1, 4))
            frac = float(target_price) - low_t
            inferred_pct = (1.0 - frac) * _pct_for_tier(low_t) + frac * _pct_for_tier(high_t)
            target_pct = float(inferred_pct) if target_pct is None else 0.5 * (target_pct + float(inferred_pct))
        elif target_pct is not None:
            # Infer continuous tier proxy from percentile if only monetary max_cost was given
            tiers = sorted(self.price_tier_pct_.keys())
            if tiers:
                tier_pcts = [_pct_for_tier(t) for t in tiers]
                target_price = float(np.interp(target_pct, tier_pcts, tiers))

        return target_price, target_pct

    def encode_query(self, prefs: UserPreferences) -> tuple[np.ndarray, dict[str, bool]]:
        """Project UserPreferences into the calibrated feature space + active criterion mask."""
        q = np.zeros(self.n_features_, dtype=np.float32)
        active = {
            "cuisine": False,
            "price": False,
            "service": False,
            "location": False,
        }

        cuisine_list = _parse_cuisine_pref(prefs.cuisines)
        if cuisine_list:
            cuisine_str = ", ".join(cuisine_list)
            q[self.slices_["cuisine_exact"]] = (
                self.exact_tfidf.transform([cuisine_str]).toarray()[0].astype(np.float32)
            )
            q[self.slices_["cuisine_word"]] = (
                0.35 * self.word_tfidf.transform([cuisine_str]).toarray()[0].astype(np.float32)
            )
            active["cuisine"] = True

        target_price, target_pct = self.resolve_price_targets(prefs)
        if target_price is not None and target_pct is not None:
            p_norm = float(np.clip((target_price - 1.0) / 3.0, 0.0, 1.0))
            scaled_pair = np.clip(
                self.num_scaler.transform(pd.DataFrame({"Price_Norm": [p_norm], "Cost_Percentile": [target_pct]}))[0],
                0.0,
                1.0,
            )
            q[self.slices_["price"]] = scaled_pair.astype(np.float32)
            active["price"] = True

        tb = _normalize_bool_pref(prefs.table_booking, "table_booking")
        od = _normalize_bool_pref(prefs.online_delivery, "online_delivery")
        if tb is not None or od is not None:
            q[self.slices_["service"]] = np.array(
                [tb if tb is not None else 0.5, od if od is not None else 0.5],
                dtype=np.float32,
            )
            active["service"] = True

        if prefs.city or prefs.country_code is not None:
            city_key = str(prefs.city).strip().lower() if prefs.city else ""
            city_val = self.city_lower_map_.get(city_key, "Other_City") if city_key else "Other_City"
            if prefs.country_code is not None:
                cc_val = str(int(prefs.country_code))
            else:
                city_country_map = getattr(self, "city_country_map_", {})
                cc_val = city_country_map.get(city_key, "UNKNOWN") if city_key else "UNKNOWN"
            loc_df = pd.DataFrame({"City_Grp": [city_val], "Country_Code": [cc_val]})
            q_loc = self.loc_encoder.transform(loc_df)[0].astype(np.float32) / np.sqrt(2.0)
            q[self.slices_["location"]] = q_loc
            active["location"] = True

        return q, active


def _row_cosine_block(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Fast cosine similarity between a 1D vector `a` and all rows of 2D matrix `b`."""
    norm_a = float(np.linalg.norm(a))
    if norm_a < 1e-8:
        return np.zeros(len(b), dtype=np.float32)
    norms_b = np.linalg.norm(b, axis=1)
    denom = np.maximum(norm_a * norms_b, 1e-8)
    return (b @ a) / denom


def _query_feature_blocks(slices: dict[str, slice]) -> tuple[tuple[slice, ...], ...]:
    """Return cuisine, price, service, and location blocks used by partial queries."""
    return (
        (slices["cuisine_exact"], slices["cuisine_word"]),
        (slices["price"],),
        (slices["service"],),
        (slices["location"],),
    )


def _mask_partial_query_features(
    features: np.ndarray,
    slices: dict[str, slice],
    pattern_ids: np.ndarray,
) -> np.ndarray:
    """Zero absent preference blocks; bit positions represent cuisine/price/service/location."""
    masked = np.asarray(features, dtype=np.float32).copy()
    patterns = np.asarray(pattern_ids, dtype=np.int64).reshape(-1)
    if len(patterns) != len(masked) or np.any(patterns < 1) or np.any(patterns > 15):
        raise ValueError("Partial-query pattern IDs must contain one non-empty 4-bit mask per row.")
    for bit, block_slices in enumerate(_query_feature_blocks(slices)):
        absent = (patterns & (1 << bit)) == 0
        if absent.any():
            for block_slice in block_slices:
                masked[absent, block_slice] = 0.0
    return masked


def _make_partial_query_training_views(
    features: np.ndarray,
    slices: dict[str, slice],
    seed: int,
    n_views: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Create balanced, randomized views spanning all 15 non-empty preference subsets."""
    if n_views < 1:
        raise ValueError("n_views must be positive.")
    base_patterns = np.resize(np.arange(1, 16, dtype=np.int64), len(features))
    rng = np.random.default_rng(seed)
    view_patterns = [rng.permutation(base_patterns) for _ in range(n_views)]
    views = [
        _mask_partial_query_features(features, slices, patterns)
        for patterns in view_patterns
    ]
    return np.concatenate(views, axis=0), np.concatenate(view_patterns, axis=0)


def _build_denoising_autoencoder(in_dim: int, latent_dim: int = 32):
    """Instantiate PyTorch DenoisingContentAutoencoder (shared by train and load)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class DenoisingContentAutoencoder(nn.Module):
        def __init__(self, d_in: int, d_lat: int = 32) -> None:
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(d_in, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(256, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Linear(128, d_lat),
            )
            self.decoder = nn.Sequential(
                nn.Linear(d_lat, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Linear(128, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Linear(256, d_in),
            )

        def encode(self, x: torch.Tensor) -> torch.Tensor:
            return F.normalize(self.encoder(x), p=2, dim=-1)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            z = self.encode(x)
            return self.decoder(z), z

    return DenoisingContentAutoencoder(in_dim, latent_dim)


def _build_neural_models(
    X_train: np.ndarray,
    X_val: np.ndarray,
    y_train_qual: np.ndarray,
    y_val_qual: np.ndarray,
    y_train_price: np.ndarray,
    y_val_price: np.ndarray,
    slices: dict[str, slice],
    seed: int = 42,
    epochs: int = 20,
) -> dict[str, Any]:
    """Train PyTorch Denoising Autoencoder & Keras Multi-Task Network strictly on X_train."""
    import keras
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset

    np.random.seed(seed)
    torch.manual_seed(seed)
    keras.utils.set_random_seed(seed)

    input_dim = int(X_train.shape[1])

    query_blocks = _query_feature_blocks(slices)

    def _mask_random_blocks(batch_x: torch.Tensor) -> torch.Tensor:
        noisy = batch_x.clone()
        bsz = noisy.size(0)
        pattern_ids = torch.randint(1, 16, (bsz,), device=noisy.device)
        for bit, block_slices in enumerate(query_blocks):
            absent = (pattern_ids & (1 << bit)) == 0
            if absent.any():
                for block_slice in block_slices:
                    noisy[absent, block_slice] = 0.0
        return noisy

    torch_model = _build_denoising_autoencoder(input_dim, latent_dim=32)
    optimizer = torch.optim.AdamW(torch_model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train)), batch_size=256, shuffle=True)
    x_val_t = torch.from_numpy(X_val)

    feat_weights = torch.ones(input_dim, dtype=torch.float32)
    feat_weights[slices["cuisine_exact"]] = 3.0
    feat_weights[slices["cuisine_word"]] = 1.5
    feat_weights[slices["price"]] = 2.0
    feat_weights[slices["service"]] = 1.5

    def _weighted_recon_loss(recon: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        w_mse = ((recon - target) ** 2 * feat_weights).mean()
        c_end = slices["cuisine_word"].stop
        c_cos = (1.0 - F.cosine_similarity(recon[:, :c_end], target[:, :c_end], dim=-1)).mean()
        full_cos = (1.0 - F.cosine_similarity(recon, target, dim=-1)).mean()
        return w_mse + 0.35 * c_cos + 0.20 * full_cos

    torch_history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    t0 = time.perf_counter()
    for _ in range(epochs):
        torch_model.train()
        running = 0.0
        for (xb,) in train_loader:
            recon, _ = torch_model(_mask_random_blocks(xb))
            loss = _weighted_recon_loss(recon, xb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += float(loss.item()) * len(xb)
        scheduler.step()

        torch_model.eval()
        with torch.no_grad():
            val_recon, _ = torch_model(x_val_t)
            v_loss = float(_weighted_recon_loss(val_recon, x_val_t))
        torch_history["train_loss"].append(running / len(X_train))
        torch_history["val_loss"].append(v_loss)
    torch_train_s = time.perf_counter() - t0

    # --- 2. Keras Multi-Task Content, Quality & Price Network ---
    inp = keras.Input(shape=(input_dim,), name="content_features")
    x_noisy = keras.layers.Dropout(0.12, name="query_mask_dropout")(inp)
    h = keras.layers.Dense(192, activation="relu")(x_noisy)
    h = keras.layers.BatchNormalization()(h)
    h = keras.layers.Dropout(0.15)(h)
    h = keras.layers.Dense(96, activation="relu")(h)
    raw_emb = keras.layers.Dense(32, activation="relu", name="latent_proj")(h)
    norm_emb = keras.layers.UnitNormalization(axis=-1, name="embedding")(raw_emb)

    dec = keras.layers.Dense(96, activation="relu")(norm_emb)
    dec = keras.layers.Dense(192, activation="relu")(dec)
    recon_out = keras.layers.Dense(input_dim, activation="linear", name="recon_head")(dec)
    qual_out = keras.layers.Dense(1, activation="sigmoid", name="quality_head")(norm_emb)
    price_out = keras.layers.Dense(1, activation="sigmoid", name="price_head")(norm_emb)

    keras_model = keras.Model(
        inputs=inp,
        outputs=[recon_out, qual_out, price_out],
        name="KerasContentNet",
    )
    keras_embedder = keras.Model(inputs=inp, outputs=norm_emb, name="KerasEmbedder")
    keras_model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=2.0e-3),
        loss={"recon_head": "mse", "quality_head": "mse", "price_head": "mse"},
        loss_weights={"recon_head": 1.0, "quality_head": 0.12, "price_head": 0.12},
    )

    X_train_masked, train_pattern_ids = _make_partial_query_training_views(
        X_train, slices, seed=seed, n_views=2
    )
    y_train_qual_augmented = np.tile(y_train_qual, 2)
    y_train_price_augmented = np.tile(y_train_price, 2)
    X_val_price_masked = X_val.copy()
    X_val_price_masked[:, slices["price"]] = 0.0

    t1 = time.perf_counter()
    hist = keras_model.fit(
        X_train_masked,
        {
            "recon_head": np.tile(X_train, (2, 1)),
            "quality_head": y_train_qual_augmented,
            "price_head": y_train_price_augmented,
        },
        validation_data=(
            X_val_price_masked,
            {"recon_head": X_val, "quality_head": y_val_qual, "price_head": y_val_price},
        ),
        epochs=epochs,
        batch_size=256,
        verbose=0,
    )
    keras_train_s = time.perf_counter() - t1

    val_recon_k, val_pred_qual, _ = keras_model.predict(X_val, verbose=0)
    vp_q = val_pred_qual.ravel()
    keras_val_recon_mse = float(np.mean((val_recon_k - X_val) ** 2))
    keras_val_rmse = float(np.sqrt(mean_squared_error(y_val_qual, vp_q)))
    keras_val_r2 = float(r2_score(y_val_qual, vp_q))
    keras_val_spearman = float(spearmanr(y_val_qual, vp_q).statistic)
    _, _, val_pred_price_masked = keras_model.predict(X_val_price_masked, verbose=0)
    vp_price_masked = val_pred_price_masked.ravel()
    keras_price_masked_rmse = float(np.sqrt(mean_squared_error(y_val_price, vp_price_masked)))
    keras_price_masked_mae = float(mean_absolute_error(y_val_price, vp_price_masked))

    return {
        "input_dim": input_dim,
        "keras_backend": str(keras.backend.backend()),
        "torch_model": torch_model,
        "torch_history": torch_history,
        "torch_train_seconds": torch_train_s,
        "keras_model": keras_model,
        "keras_embedder": keras_embedder,
        "keras_history": {k: [float(v) for v in vals] for k, vals in hist.history.items()},
        "keras_train_seconds": keras_train_s,
        "keras_val_recon_mse": keras_val_recon_mse,
        "keras_val_rmse": keras_val_rmse,
        "keras_val_r2": keras_val_r2,
        "keras_val_spearman": keras_val_spearman,
        "keras_price_masked_input_rmse": keras_price_masked_rmse,
        "keras_price_masked_input_mae": keras_price_masked_mae,
        "keras_price_eval_condition": "price feature block zeroed for held-out validation inference",
        "partial_query_mask_patterns": int(len(np.unique(train_pattern_ids))),
        "partial_query_mask_views_per_row": 2,
    }


class RestaurantRecommenderSystem:
    """Unified, fit-safe multi-model content-based restaurant recommender."""

    def __init__(
        self,
        random_state: int = 42,
        min_city_freq: int = 1,
        split_strategy: str = "stratified_item",
    ) -> None:
        if split_strategy not in {"stratified_item", "brand_disjoint"}:
            raise ValueError(
                f"Invalid split_strategy '{split_strategy}'. Choose 'stratified_item' or 'brand_disjoint'."
            )
        self.random_state = random_state
        self.min_city_freq = min_city_freq
        self.split_strategy = split_strategy
        self.dataset_sha256: str = ""
        self.df_raw: pd.DataFrame | None = None
        self.df_clean: pd.DataFrame | None = None
        self.df: pd.DataFrame | None = None
        self.audit: dict[str, Any] = {}
        self.stat_preprocessor = StatisticalPreprocessor()
        self.feature_space = ContentFeatureSpace(min_city_freq=min_city_freq)
        self.X_all: np.ndarray | None = None
        self.X_train: np.ndarray | None = None
        self.X_val: np.ndarray | None = None
        self.train_idx: np.ndarray | None = None
        self.val_idx: np.ndarray | None = None
        self.Z_torch: np.ndarray | None = None
        self.Z_keras: np.ndarray | None = None
        self.keras_pred_quality: np.ndarray | None = None
        self.keras_pred_price: np.ndarray | None = None
        self.neural_artifacts: dict[str, Any] = {}
        self.kmeans_model: KMeans | None = None
        self.pca_2d: np.ndarray | None = None
        self.cluster_silhouette: dict[int, float] = {}
        self.last_query_meta_: dict[str, Any] = {}

    def fit(self, csv_path: str | Path | None = None, epochs: int = 20) -> "RestaurantRecommenderSystem":
        """Strictly sequential pipeline: clean -> split -> train-only fit -> transform -> train."""
        resolved = resolve_dataset_path(csv_path)
        self.dataset_sha256 = compute_file_sha256(resolved)
        self.df_raw = pd.read_csv(resolved, encoding="utf-8-sig")

        # Step 1: Deterministic row-level cleaning (zero global statistics)
        self.df_clean, self.audit = clean_restaurants_deterministic(self.df_raw)

        # Step 2: Train/validation split BEFORE fitting ANY statistic or encoder
        idx_all = np.arange(len(self.df_clean))
        if self.split_strategy == "brand_disjoint":
            gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=self.random_state)
            train_idx, val_idx = next(gss.split(idx_all, groups=self.df_clean["Canonical_Brand"]))
        else:
            strat_col = self.df_clean["Price range"].astype(str) + "_" + self.df_clean["Is_Rated"].astype(str)
            train_idx, val_idx = train_test_split(
                idx_all,
                test_size=0.20,
                random_state=self.random_state,
                stratify=strat_col,
            )
        self.train_idx = train_idx
        self.val_idx = val_idx

        df_train_det = self.df_clean.iloc[train_idx]
        df_val_det = self.df_clean.iloc[val_idx]
        brand_overlap = len(set(df_train_det["Canonical_Brand"]) & set(df_val_det["Canonical_Brand"]))

        # Step 3: Stage 2 statistical preprocessing fitted strictly on df_train_det
        df_train = self.stat_preprocessor.fit_transform(df_train_det)
        df_val = self.stat_preprocessor.transform(df_val_det)
        self.df = self.stat_preprocessor.transform(self.df_clean)

        self.audit["split_strategy"] = self.split_strategy
        self.audit["brand_overlap_train_val"] = int(brand_overlap)
        self.audit["rated_mean"] = self.stat_preprocessor.rated_mean_
        self.audit["vote_prior_m"] = self.stat_preprocessor.vote_prior_m_
        self.audit["train_rows"] = len(train_idx)
        self.audit["val_rows"] = len(val_idx)
        self.audit["dataset_sha256"] = self.dataset_sha256

        # Step 4: Content feature encoders fitted strictly on df_train
        self.X_train = self.feature_space.fit_transform(df_train, stat_prep=self.stat_preprocessor)
        self.X_val = self.feature_space.transform(df_val)
        self.X_all = self.feature_space.transform(self.df)

        # Step 5: Train neural representation models strictly on X_train, validate on X_val
        y_train_qual = df_train["Quality_Score"].to_numpy(dtype=np.float32)
        y_val_qual = df_val["Quality_Score"].to_numpy(dtype=np.float32)
        y_train_price = df_train["Price_Norm"].to_numpy(dtype=np.float32)
        y_val_price = df_val["Price_Norm"].to_numpy(dtype=np.float32)

        self.neural_artifacts = _build_neural_models(
            self.X_train,
            self.X_val,
            y_train_qual,
            y_val_qual,
            y_train_price,
            y_val_price,
            slices=self.feature_space.slices_,
            seed=self.random_state,
            epochs=epochs,
        )

        # Compute latent embeddings & multi-task quality/price head predictions for the catalog
        self._refresh_neural_catalog_cache()

        # Step 6: Market segmentation clustering fitted on training features only, applied to all
        self._fit_clusters()
        return self

    def _refresh_neural_catalog_cache(self) -> None:
        import torch

        assert self.X_all is not None and self.neural_artifacts
        torch_model = self.neural_artifacts["torch_model"]
        torch_model.eval()
        with torch.no_grad():
            self.Z_torch = torch_model.encode(torch.from_numpy(self.X_all)).numpy()

        keras_embedder = self.neural_artifacts["keras_embedder"]
        keras_model = self.neural_artifacts["keras_model"]
        self.Z_keras = keras_embedder.predict(self.X_all, verbose=0)
        _, pred_q, pred_p = keras_model.predict(self.X_all, verbose=0)
        self.keras_pred_quality = pred_q.ravel()
        self.keras_pred_price = pred_p.ravel()

    def _cluster_inputs(self, X_mat: np.ndarray, df_part: pd.DataFrame) -> np.ndarray:
        sl = self.feature_space.slices_
        return np.hstack([
            X_mat[:, sl["cuisine_exact"]],
            X_mat[:, sl["price"]],
            X_mat[:, sl["service"]],
            df_part[["Quality_Score"]].to_numpy(dtype=np.float32),
        ])

    def _fit_clusters(self) -> None:
        """Fit PCA + KMeans strictly on training records, then assign cluster labels to all."""
        assert self.X_train is not None and self.X_all is not None and self.df is not None and self.train_idx is not None
        df_train = self.df.iloc[self.train_idx]
        train_mat = self._cluster_inputs(self.X_train, df_train)
        all_mat = self._cluster_inputs(self.X_all, self.df)

        pca = PCA(n_components=min(20, train_mat.shape[1]), random_state=self.random_state)
        reduced_train = pca.fit_transform(train_mat)
        reduced_all = pca.transform(all_mat)
        self.pca_2d = reduced_all[:, :2]

        sample_idx = np.random.default_rng(self.random_state).choice(
            len(reduced_train), size=min(2500, len(reduced_train)), replace=False
        )
        best_k, best_score = 4, -1.0
        self.cluster_silhouette = {}
        for k in range(3, 8):
            km = KMeans(n_clusters=k, n_init=10, random_state=self.random_state)
            labels = km.fit_predict(reduced_train)
            score = float(silhouette_score(reduced_train[sample_idx], labels[sample_idx]))
            self.cluster_silhouette[k] = score
            if score > best_score:
                best_score = score
                best_k = k

        self.kmeans_model = KMeans(n_clusters=best_k, n_init=10, random_state=self.random_state)
        self.kmeans_model.fit(reduced_train)
        self.df["Cluster"] = self.kmeans_model.predict(reduced_all)
        self.df["PCA_1"] = self.pca_2d[:, 0]
        self.df["PCA_2"] = self.pca_2d[:, 1]

    def _apply_filters(self, prefs: UserPreferences) -> np.ndarray:
        """Build boolean mask for explicit hard eligibility constraints.

        Strict monetary budget semantics:
        When `max_cost` is supplied, records whose original `Average Cost for two` is missing
        (`Cost_Was_Zero == 1`) are EXCLUDED by default unless `allow_estimated_cost=True`.
        """
        assert self.df is not None
        mask = np.ones(len(self.df), dtype=bool)
        if prefs.min_rating > 0:
            mask &= (self.df["Aggregate rating"] >= float(prefs.min_rating)).to_numpy()
        if prefs.strict_city and prefs.city:
            mask &= (self.df["City_Clean"].str.lower() == prefs.city.strip().lower()).to_numpy()
        if prefs.country_code is not None and (
            prefs.strict_country or prefs.strict_city or prefs.max_cost is not None
        ):
            mask &= (self.df["Country Code"] == int(prefs.country_code)).to_numpy()
        if prefs.max_cost is not None:
            if prefs.budget_currency is not None:
                mask &= (self.df["Currency_Clean"] == prefs.budget_currency).to_numpy()
            if prefs.allow_estimated_cost:
                mask &= (self.df["Cost_Imputed"] <= float(prefs.max_cost)).to_numpy()
            else:
                mask &= (
                    (self.df["Cost_Was_Zero"] == 0)
                    & (self.df["Average Cost for two"] <= float(prefs.max_cost))
                ).to_numpy()
        if prefs.strict_services:
            od = _normalize_bool_pref(prefs.online_delivery, "online_delivery")
            tb = _normalize_bool_pref(prefs.table_booking, "table_booking")
            if od is not None:
                mask &= (self.df["Online_Delivery_Bin"] == od).to_numpy()
            if tb is not None:
                mask &= (self.df["Table_Booking_Bin"] == tb).to_numpy()
        return mask

    def _validate_location_preferences(self, prefs: UserPreferences) -> None:
        """Reject contradictory known city/country pairs and ambiguous city-only queries."""
        assert self.df is not None
        if prefs.country_code is not None and prefs.budget_currency is not None:
            country_rows = self.df[self.df["Country Code"].eq(int(prefs.country_code))]
            if not country_rows["Currency_Clean"].eq(prefs.budget_currency).any():
                labels = sorted(country_rows["Currency_Clean"].dropna().astype(str).unique().tolist())
                raise ValueError(
                    f"budget_currency {prefs.budget_currency!r} is not present in country_code "
                    f"{prefs.country_code}; available source labels: {labels}."
                )
        if prefs.city is None:
            return
        city_mask = self.df["City_Clean"].astype(str).str.casefold().eq(prefs.city.casefold())
        matching_countries = set(self.df.loc[city_mask, "Country Code"].astype(int).tolist())
        if len(matching_countries) > 1 and prefs.country_code is None:
            raise ValueError(
                f"City '{prefs.city}' occurs in multiple supported countries; provide country_code."
            )
        if matching_countries and prefs.country_code is not None and int(prefs.country_code) not in matching_countries:
            raise ValueError(
                f"City '{prefs.city}' is not present in country_code {prefs.country_code}."
            )

    def diagnose_empty_filters(self, prefs: UserPreferences) -> list[str]:
        """Identify which constraint(s) eliminated all eligible candidates."""
        assert self.df is not None
        causes: list[str] = []
        if prefs.strict_city and prefs.city:
            cnt = int((self.df["City_Clean"].str.lower() == prefs.city.strip().lower()).sum())
            if cnt == 0:
                causes.append(f"city='{prefs.city}' (0 restaurants in catalog)")
        if prefs.country_code is not None and (
            prefs.strict_country or prefs.strict_city or prefs.max_cost is not None
        ):
            cnt = int((self.df["Country Code"] == int(prefs.country_code)).sum())
            if cnt == 0:
                causes.append(f"country_code={prefs.country_code} (0 restaurants)")
        if prefs.max_cost is not None:
            m_cur = self.df["Country Code"].eq(int(prefs.country_code))
            if prefs.budget_currency:
                m_cur &= self.df["Currency_Clean"].eq(prefs.budget_currency)
            obs_matches = int(
                (m_cur & (self.df["Cost_Was_Zero"] == 0) & (self.df["Average Cost for two"] <= float(prefs.max_cost))).sum()
            )
            imp_matches = int((m_cur & (self.df["Cost_Imputed"] <= float(prefs.max_cost))).sum())
            if not prefs.allow_estimated_cost and obs_matches == 0 and imp_matches > 0:
                causes.append(
                    f"max_cost={prefs.max_cost} excluded {imp_matches} unknown/imputed-cost entries "
                    f"(set allow_estimated_cost=True to allow estimates)"
                )
            elif imp_matches == 0:
                causes.append(
                    f"max_cost={prefs.max_cost} in currency/country "
                    f"{prefs.budget_currency or prefs.country_code} (0 matches)"
                )
        if prefs.min_rating > 0:
            if int((self.df["Aggregate rating"] >= float(prefs.min_rating)).sum()) == 0:
                causes.append(f"min_rating>={prefs.min_rating} (0 matches)")
        if not causes:
            causes.append("combined strict filters yielded 0 intersecting restaurants")
        return causes

    def _simple_tfidf_scores(self, prefs: UserPreferences) -> np.ndarray:
        """Simpler single-criterion TF-IDF cuisine cosine baseline."""
        assert self.df is not None and self.X_all is not None
        q, active = self.feature_space.encode_query(prefs)
        if not active["cuisine"]:
            return np.zeros(len(self.df), dtype=np.float32)
        sl = self.feature_space.slices_
        c_slice = slice(sl["cuisine_exact"].start, sl["cuisine_exact"].stop)
        return _row_cosine_block(q[c_slice], self.X_all[:, c_slice])

    def _sklearn_scores(self, prefs: UserPreferences) -> np.ndarray:
        """Compute interpretable block-weighted cosine similarity using tier + Cost_Percentile."""
        assert self.df is not None and self.X_all is not None
        q, active = self.feature_space.encode_query(prefs)
        sl = self.feature_space.slices_
        w = prefs.weights

        total = np.zeros(len(self.df), dtype=np.float32)
        active_weight_sum = 0.0

        # 1. Cuisine similarity (exact TF-IDF + soft word-ngram TF-IDF)
        if active["cuisine"]:
            c_slice = slice(sl["cuisine_exact"].start, sl["cuisine_word"].stop)
            sim_c = _row_cosine_block(q[c_slice], self.X_all[:, c_slice])
            total += float(w.get("cuisine", 0.40)) * sim_c
            active_weight_sum += float(w.get("cuisine", 0.40))

        # 2. Calibrated price similarity blending Price Range tier (65%) + Cost_Percentile (35%)
        target_p, target_pct = self.feature_space.resolve_price_targets(prefs)
        if target_p is not None and target_pct is not None:
            p_diff = np.abs(self.df["Price range"].to_numpy(dtype=np.float32) - float(target_p))
            tier_sim = np.clip(1.0 - p_diff / 3.0, 0.0, 1.0)
            pct_diff = np.abs(self.df["Cost_Percentile"].to_numpy(dtype=np.float32) - float(target_pct))
            pct_sim = np.clip(1.0 - pct_diff, 0.0, 1.0)
            sim_p = 0.65 * tier_sim + 0.35 * pct_sim
            total += float(w.get("price", 0.18)) * sim_p
            active_weight_sum += float(w.get("price", 0.18))

        # 3. Dining service alignment
        tb = _normalize_bool_pref(prefs.table_booking, "table_booking")
        od = _normalize_bool_pref(prefs.online_delivery, "online_delivery")
        if tb is not None or od is not None:
            srv_scores = []
            if tb is not None:
                srv_scores.append((self.df["Table_Booking_Bin"].to_numpy(dtype=np.float32) == tb).astype(np.float32))
            if od is not None:
                srv_scores.append((self.df["Online_Delivery_Bin"].to_numpy(dtype=np.float32) == od).astype(np.float32))
            sim_s = np.mean(srv_scores, axis=0)
            total += float(w.get("service", 0.12)) * sim_s
            active_weight_sum += float(w.get("service", 0.12))

        # 4. Location alignment (exact city = 1.0, same country = 0.4, else 0.0)
        if prefs.city or prefs.country_code is not None:
            sim_l = np.zeros(len(self.df), dtype=np.float32)
            if prefs.country_code is not None:
                sim_l = np.where(self.df["Country Code"] == int(prefs.country_code), 0.4, 0.0).astype(np.float32)
            if prefs.city:
                city_match = (self.df["City_Clean"].str.lower() == prefs.city.strip().lower()).to_numpy()
                if city_match.any():
                    inferred_cc = int(self.df.loc[city_match, "Country Code"].mode().iloc[0])
                    sim_l = np.where(self.df["Country Code"] == inferred_cc, 0.4, sim_l).astype(np.float32)
                sim_l = np.where(city_match, 1.0, sim_l).astype(np.float32)
            total += float(w.get("location", 0.12)) * sim_l
            active_weight_sum += float(w.get("location", 0.12))

        # 5. Bayesian quality credibility prior
        w_q = float(w.get("quality", 0.18))
        total += w_q * self.df["Quality_Score"].to_numpy(dtype=np.float32)
        active_weight_sum += w_q

        return total / max(active_weight_sum, 1e-8)

    def _pytorch_scores(self, prefs: UserPreferences) -> np.ndarray:
        """Encode user preferences through PyTorch Autoencoder & score by 32-D latent cosine."""
        import torch

        assert self.Z_torch is not None and self.df is not None
        q, _ = self.feature_space.encode_query(prefs)
        torch_model = self.neural_artifacts["torch_model"]
        torch_model.eval()
        with torch.no_grad():
            z_q = torch_model.encode(torch.from_numpy(q).unsqueeze(0)).squeeze(0).numpy()
        latent_cos = np.clip((self.Z_torch @ z_q + 1.0) / 2.0, 0.0, 1.0)
        return 0.85 * latent_cos + 0.15 * self.df["Quality_Score"].to_numpy(dtype=np.float32)

    def _keras_scores(self, prefs: UserPreferences) -> np.ndarray:
        """Encode preferences via Keras Multi-Task Net using recon embedding + quality + price heads."""
        assert (
            self.Z_keras is not None
            and self.df is not None
            and self.keras_pred_quality is not None
            and self.keras_pred_price is not None
        )
        q, _ = self.feature_space.encode_query(prefs)
        keras_embedder = self.neural_artifacts["keras_embedder"]
        z_q = keras_embedder.predict(q.reshape(1, -1), verbose=0)[0]
        latent_cos = np.clip((self.Z_keras @ z_q + 1.0) / 2.0, 0.0, 1.0)

        target_p, _ = self.feature_space.resolve_price_targets(prefs)
        if target_p is not None:
            target_p_norm = float(np.clip((target_p - 1.0) / 3.0, 0.0, 1.0))
            price_head_align = np.clip(1.0 - np.abs(self.keras_pred_price - target_p_norm), 0.0, 1.0)
            return (
                0.70 * latent_cos
                + 0.12 * price_head_align
                + 0.09 * self.keras_pred_quality
                + 0.09 * self.df["Quality_Score"].to_numpy(dtype=np.float32)
            )
        return (
            0.80 * latent_cos
            + 0.10 * self.keras_pred_quality
            + 0.10 * self.df["Quality_Score"].to_numpy(dtype=np.float32)
        )

    def _score_matrix_for_model(self, prefs: UserPreferences, model_key: str) -> np.ndarray:
        assert self.df is not None
        if model_key == "popularity":
            return self.df["Quality_Score"].to_numpy(dtype=np.float32)
        if model_key == "simple_tfidf":
            return self._simple_tfidf_scores(prefs)
        if model_key == "sklearn":
            return self._sklearn_scores(prefs)
        if model_key == "pytorch":
            return self._pytorch_scores(prefs)
        if model_key == "keras":
            return self._keras_scores(prefs)
        raise ValueError(
            f"Unknown model '{model_key}'. Choose: popularity, simple_tfidf, sklearn, pytorch, keras."
        )

    def score_components_for_restaurants(
        self,
        prefs: UserPreferences,
        model: str,
        restaurant_ids: list[int],
    ) -> list[dict[str, float]]:
        """Return weighted score terms for selected catalog rows using the active model formula."""
        assert self.df is not None and self.X_all is not None
        validate_preferences(prefs)
        model_key = model.lower().strip()
        index_by_id = {
            int(restaurant_id): index
            for index, restaurant_id in enumerate(self.df["Restaurant ID"].to_numpy())
        }
        try:
            indices = np.asarray([index_by_id[int(restaurant_id)] for restaurant_id in restaurant_ids])
        except KeyError as exc:
            raise ValueError(f"Unknown restaurant ID in score explanation: {exc.args[0]}.") from exc

        if model_key == "popularity":
            quality = self.df["Quality_Score"].to_numpy(dtype=np.float32)[indices]
            return [{"Bayesian quality/popularity score": float(value)} for value in quality]

        if model_key == "simple_tfidf":
            cuisine_score = self._simple_tfidf_scores(prefs)[indices]
            return [{"Cuisine TF-IDF cosine": float(value)} for value in cuisine_score]

        if model_key == "sklearn":
            query, active = self.feature_space.encode_query(prefs)
            slices = self.feature_space.slices_
            weights = prefs.weights
            raw_components: list[tuple[str, np.ndarray, float]] = []

            if active["cuisine"]:
                cuisine_slice = slice(slices["cuisine_exact"].start, slices["cuisine_word"].stop)
                cuisine_similarity = _row_cosine_block(query[cuisine_slice], self.X_all[indices, cuisine_slice])
                raw_components.append(
                    ("Cuisine similarity", cuisine_similarity, float(weights.get("cuisine", 0.40)))
                )

            target_price, target_percentile = self.feature_space.resolve_price_targets(prefs)
            if target_price is not None and target_percentile is not None:
                tier_difference = np.abs(
                    self.df.iloc[indices]["Price range"].to_numpy(dtype=np.float32) - float(target_price)
                )
                tier_similarity = np.clip(1.0 - tier_difference / 3.0, 0.0, 1.0)
                percentile_difference = np.abs(
                    self.df.iloc[indices]["Cost_Percentile"].to_numpy(dtype=np.float32)
                    - float(target_percentile)
                )
                percentile_similarity = np.clip(1.0 - percentile_difference, 0.0, 1.0)
                price_similarity = 0.65 * tier_similarity + 0.35 * percentile_similarity
                raw_components.append(
                    ("Price compatibility", price_similarity, float(weights.get("price", 0.18)))
                )

            table_booking = _normalize_bool_pref(prefs.table_booking, "table_booking")
            online_delivery = _normalize_bool_pref(prefs.online_delivery, "online_delivery")
            if table_booking is not None or online_delivery is not None:
                service_scores = []
                if table_booking is not None:
                    service_scores.append(
                        (self.df.iloc[indices]["Table_Booking_Bin"].to_numpy(dtype=np.float32) == table_booking)
                        .astype(np.float32)
                    )
                if online_delivery is not None:
                    service_scores.append(
                        (self.df.iloc[indices]["Online_Delivery_Bin"].to_numpy(dtype=np.float32) == online_delivery)
                        .astype(np.float32)
                    )
                service_similarity = np.mean(service_scores, axis=0)
                raw_components.append(
                    ("Service alignment", service_similarity, float(weights.get("service", 0.12)))
                )

            if prefs.city or prefs.country_code is not None:
                location_scores = np.zeros(len(self.df), dtype=np.float32)
                if prefs.country_code is not None:
                    location_scores = np.where(
                        self.df["Country Code"].to_numpy() == int(prefs.country_code), 0.4, 0.0
                    ).astype(np.float32)
                if prefs.city:
                    city_match_all = (
                        self.df["City_Clean"].str.lower() == prefs.city.strip().lower()
                    ).to_numpy()
                    if city_match_all.any():
                        inferred_country = int(
                            self.df.loc[city_match_all, "Country Code"].mode().iloc[0]
                        )
                        location_scores = np.where(
                            self.df["Country Code"].to_numpy() == inferred_country,
                            0.4,
                            location_scores,
                        ).astype(np.float32)
                    location_scores = np.where(city_match_all, 1.0, location_scores).astype(np.float32)
                raw_components.append(
                    ("Location alignment", location_scores[indices], float(weights.get("location", 0.12)))
                )

            quality = self.df["Quality_Score"].to_numpy(dtype=np.float32)[indices]
            raw_components.append(("Quality prior", quality, float(weights.get("quality", 0.18))))
            active_weight_sum = sum(weight for _, _, weight in raw_components)
            return [
                {
                    name: float(weight * values[row_position] / max(active_weight_sum, 1e-8))
                    for name, values, weight in raw_components
                }
                for row_position in range(len(indices))
            ]

        query, _ = self.feature_space.encode_query(prefs)
        if model_key == "pytorch":
            import torch

            assert self.Z_torch is not None
            torch_model = self.neural_artifacts["torch_model"]
            torch_model.eval()
            with torch.no_grad():
                query_embedding = torch_model.encode(torch.from_numpy(query).unsqueeze(0)).squeeze(0).numpy()
            latent_similarity = np.clip((self.Z_torch[indices] @ query_embedding + 1.0) / 2.0, 0.0, 1.0)
            quality = self.df["Quality_Score"].to_numpy(dtype=np.float32)[indices]
            return [
                {
                    "Latent similarity (85%)": float(0.85 * latent_similarity[position]),
                    "Quality prior (15%)": float(0.15 * quality[position]),
                }
                for position in range(len(indices))
            ]

        if model_key == "keras":
            assert (
                self.Z_keras is not None
                and self.keras_pred_quality is not None
                and self.keras_pred_price is not None
            )
            keras_embedder = self.neural_artifacts["keras_embedder"]
            query_embedding = keras_embedder.predict(query.reshape(1, -1), verbose=0)[0]
            latent_similarity = np.clip((self.Z_keras[indices] @ query_embedding + 1.0) / 2.0, 0.0, 1.0)
            quality_prediction = self.keras_pred_quality[indices]
            quality = self.df["Quality_Score"].to_numpy(dtype=np.float32)[indices]
            target_price, _ = self.feature_space.resolve_price_targets(prefs)
            if target_price is not None:
                normalized_target = float(np.clip((target_price - 1.0) / 3.0, 0.0, 1.0))
                price_alignment = np.clip(
                    1.0 - np.abs(self.keras_pred_price[indices] - normalized_target), 0.0, 1.0
                )
                return [
                    {
                        "Latent similarity (70%)": float(0.70 * latent_similarity[position]),
                        "Price-head compatibility (12%)": float(0.12 * price_alignment[position]),
                        "Auxiliary quality prediction (9%)": float(0.09 * quality_prediction[position]),
                        "Quality prior (9%)": float(0.09 * quality[position]),
                    }
                    for position in range(len(indices))
                ]
            return [
                {
                    "Latent similarity (80%)": float(0.80 * latent_similarity[position]),
                    "Auxiliary quality prediction (10%)": float(0.10 * quality_prediction[position]),
                    "Quality prior (10%)": float(0.10 * quality[position]),
                }
                for position in range(len(indices))
            ]

        raise ValueError(
            f"Unknown model '{model_key}'. Choose: popularity, simple_tfidf, sklearn, pytorch, keras."
        )

    def _select_top_indices(
        self,
        ordered_candidates: np.ndarray,
        top_k: int,
        diverse_brands: bool,
    ) -> list[int]:
        assert self.df is not None
        if not diverse_brands:
            return ordered_candidates[:top_k].tolist()
        seen_brands: set[str] = set()
        selected: list[int] = []
        brands = self.df["Canonical_Brand"].to_numpy()
        for idx in ordered_candidates:
            brand = str(brands[idx])
            if brand not in seen_brands:
                seen_brands.add(brand)
                selected.append(int(idx))
                if len(selected) >= top_k:
                    break
        return selected

    def _format_recommendations(self, top_idx: list[int], scores: np.ndarray) -> pd.DataFrame:
        assert self.df is not None
        if not top_idx:
            return pd.DataFrame(columns=RECOMMENDATION_OUTPUT_COLUMNS)
        cols = [
            "Restaurant ID",
            "Restaurant Name",
            "City_Clean",
            "Country_Name",
            "Cuisines_Clean",
            "Price range",
            "Average Cost for two",
            "Cost_Imputed",
            "Cost_Was_Zero",
            "Currency_Clean",
            "Has Table booking",
            "Has Online delivery",
            "Aggregate rating",
            "Rating text",
            "Votes",
            "Bayesian_Rating",
            "Coords_Is_Imputed",
        ]
        res = self.df.iloc[top_idx][cols].copy()
        res["Cost_Imputed"] = np.round(res["Cost_Imputed"], 2)
        res["Cost_Source"] = np.where(res["Cost_Was_Zero"] == 1, "Imputed Estimate", "Observed")
        res = res.rename(columns={
            "City_Clean": "City",
            "Cuisines_Clean": "Cuisines",
            "Currency_Clean": "Currency",
        })
        res["Match_Score"] = np.round(scores[top_idx], 4)
        res.insert(0, "Rank", range(1, len(res) + 1))
        return res[RECOMMENDATION_OUTPUT_COLUMNS].reset_index(drop=True)

    def recommend(
        self,
        prefs: UserPreferences,
        top_k: int = 10,
        model: str = "sklearn",
        relax_on_empty: bool = False,
        candidate_indices: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Return top-K recommended restaurants matching user preferences.

        Guarantees:
        - By default (`relax_on_empty=False`), zero matches return an explicit empty
          DataFrame with diagnostics in `self.last_query_meta_`.
        - Even when `relax_on_empty=True`, strict city/country boundaries and
          unknown-cost exclusions remain preserved.
        - Custom `prefs.weights` configure `model="sklearn"` only; other engines use
          distinct fixed ranking strategies (disclosed in `last_query_meta_`).
        """
        assert self.df is not None
        validate_preferences(prefs)
        self._validate_location_preferences(prefs)
        if not isinstance(relax_on_empty, (bool, np.bool_)):
            raise ValueError("relax_on_empty must be a strict boolean.")
        if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)) or int(top_k) < 1:
            raise ValueError(f"top_k must be a positive integer, got {top_k}.")
        top_k = int(top_k)

        model_key = model.lower().strip()
        scores = self._score_matrix_for_model(prefs, model_key)

        custom_weights_supplied = (
            set(prefs.weights.keys()) != set(DEFAULT_CRITERION_WEIGHTS.keys())
            or any(abs(float(prefs.weights.get(k, 0.0)) - v) > 1e-9 for k, v in DEFAULT_CRITERION_WEIGHTS.items())
        )
        weights_note = None
        if custom_weights_supplied and model_key != "sklearn":
            weights_note = (
                f"Custom criterion weights apply only to 'sklearn'; engine '{model_key}' "
                f"uses fixed strategy '{RANKING_STRATEGIES[model_key]}'."
            )
            logger.info(weights_note)

        eligible_mask = self._apply_filters(prefs)
        if candidate_indices is not None:
            pool_mask = np.zeros(len(self.df), dtype=bool)
            pool_mask[candidate_indices] = True
            eligible_mask &= pool_mask

        candidate_idx = np.where(eligible_mask)[0]
        relaxed: list[str] = []

        if len(candidate_idx) == 0 and relax_on_empty:
            if prefs.strict_services:
                p_rel = UserPreferences(
                    cuisines=prefs.cuisines,
                    price_range=prefs.price_range,
                    max_cost=prefs.max_cost,
                    budget_currency=prefs.budget_currency,
                    allow_estimated_cost=prefs.allow_estimated_cost,
                    city=prefs.city,
                    country_code=prefs.country_code,
                    online_delivery=prefs.online_delivery,
                    table_booking=prefs.table_booking,
                    min_rating=prefs.min_rating,
                    strict_city=prefs.strict_city,
                    strict_country=prefs.strict_country,
                    strict_services=False,
                    diverse_brands=prefs.diverse_brands,
                    weights=dict(prefs.weights),
                )
                cand_try = np.where(
                    self._apply_filters(p_rel) & (pool_mask if candidate_indices is not None else True)
                )[0]
                if len(cand_try) > 0:
                    candidate_idx = cand_try
                    relaxed.append("strict_services")

            if len(candidate_idx) == 0 and prefs.min_rating > 0:
                p_rel2 = UserPreferences(
                    cuisines=prefs.cuisines,
                    price_range=prefs.price_range,
                    max_cost=prefs.max_cost,
                    budget_currency=prefs.budget_currency,
                    allow_estimated_cost=prefs.allow_estimated_cost,
                    city=prefs.city,
                    country_code=prefs.country_code,
                    online_delivery=prefs.online_delivery,
                    table_booking=prefs.table_booking,
                    min_rating=0.0,
                    strict_city=prefs.strict_city,
                    strict_country=prefs.strict_country,
                    strict_services=False,
                    diverse_brands=prefs.diverse_brands,
                    weights=dict(prefs.weights),
                )
                cand_try = np.where(
                    self._apply_filters(p_rel2) & (pool_mask if candidate_indices is not None else True)
                )[0]
                if len(cand_try) > 0:
                    candidate_idx = cand_try
                    if prefs.strict_services:
                        relaxed.append("strict_services")
                    relaxed.append(f"min_rating>={prefs.min_rating}")

        if len(candidate_idx) == 0:
            causes = self.diagnose_empty_filters(prefs)
            self.last_query_meta_ = {
                "status": "empty",
                "model": model_key,
                "ranking_strategy": RANKING_STRATEGIES[model_key],
                "custom_weights_applied": model_key == "sklearn",
                "weights_note": weights_note,
                "matched_candidates": 0,
                "relaxed_constraints": relaxed,
                "blocking_filters": causes,
                "message": "No restaurants matched the strict constraints: " + "; ".join(causes),
            }
            logger.warning(self.last_query_meta_["message"])
            return pd.DataFrame(columns=RECOMMENDATION_OUTPUT_COLUMNS)

        ordered = candidate_idx[np.argsort(-scores[candidate_idx])]
        top_idx = self._select_top_indices(ordered, top_k=top_k, diverse_brands=prefs.diverse_brands)
        self.last_query_meta_ = {
            "status": "relaxed" if relaxed else "ok",
            "model": model_key,
            "ranking_strategy": RANKING_STRATEGIES[model_key],
            "custom_weights_applied": model_key == "sklearn",
            "weights_note": weights_note,
            "matched_candidates": int(len(candidate_idx)),
            "returned_rows": len(top_idx),
            "relaxed_constraints": relaxed,
            "blocking_filters": [],
            "message": f"Returned {len(top_idx)} of {len(candidate_idx)} matching restaurants."
            + (f" Relaxed: {relaxed}" if relaxed else ""),
        }
        return self._format_recommendations(top_idx, scores)

    def lookup_restaurants(
        self,
        restaurant_query: int | str,
        city: str | None = None,
    ) -> pd.DataFrame:
        """Inspect matching restaurants for ID or city-based disambiguation."""
        assert self.df is not None
        if isinstance(restaurant_query, (int, np.integer)):
            sub = self.df[self.df["Restaurant ID"] == int(restaurant_query)]
        else:
            q_str = str(restaurant_query).strip().lower()
            exact = self.df[self.df["Restaurant Name"].str.lower() == q_str]
            sub = exact if len(exact) > 0 else self.df[
                self.df["Restaurant Name"].str.lower().str.contains(q_str, na=False, regex=False)
            ]
        if city:
            sub = sub[sub["City_Clean"].str.lower() == city.strip().lower()]
        return (
            sub[["Restaurant ID", "Restaurant Name", "City_Clean", "Locality", "Cuisines_Clean", "Price range", "Aggregate rating", "Votes"]]
            .rename(columns={"City_Clean": "City", "Cuisines_Clean": "Cuisines"})
            .sort_values(["Votes", "Aggregate rating"], ascending=False)
            .reset_index(drop=True)
        )

    def recommend_similar(
        self,
        restaurant_query: int | str,
        top_k: int = 5,
        model: str = "sklearn",
        same_city: bool = False,
        city: str | None = None,
        strict_unique: bool = False,
    ) -> tuple[pd.Series, pd.DataFrame]:
        """Item-to-item 'More Like This' search supporting ID and city disambiguation."""
        assert self.df is not None and self.X_all is not None and self.Z_torch is not None and self.Z_keras is not None
        if city is not None and (not isinstance(city, str) or not city.strip()):
            raise ValueError("city must be a non-empty string or None.")
        if city is not None:
            city = city.strip()
        matches_df = self.lookup_restaurants(restaurant_query, city=city)
        if len(matches_df) == 0:
            raise ValueError(f"Seed restaurant '{restaurant_query}' (city={city}) not found.")
        if len(matches_df) > 1:
            preview = matches_df[["Restaurant ID", "Restaurant Name", "City", "Locality", "Votes"]].head(5).to_dict("records")
            if strict_unique:
                raise ValueError(
                    f"Ambiguous restaurant query '{restaurant_query}' matched {len(matches_df)} outlets. "
                    f"Pass Restaurant ID or `city=...`. Sample matches: {preview}"
                )
            logger.warning(
                "Restaurant query '%s' matched %d outlets; selecting highest-voted outlet ID=%s (%s). "
                "Pass Restaurant ID or city for exact disambiguation.",
                restaurant_query,
                len(matches_df),
                matches_df.iloc[0]["Restaurant ID"],
                matches_df.iloc[0]["City"],
            )

        chosen_id = int(matches_df.iloc[0]["Restaurant ID"])
        seed_pos = int(np.where(self.df["Restaurant ID"].to_numpy() == chosen_id)[0][0])
        seed_row = self.df.iloc[seed_pos]

        emb_map = {
            "sklearn": self.X_all,
            "pytorch": self.Z_torch,
            "keras": self.Z_keras,
        }
        mat = emb_map.get(model.lower().strip())
        if mat is None:
            raise ValueError("Item similarity supports: sklearn, pytorch, keras.")

        sims = cosine_similarity(mat[seed_pos : seed_pos + 1], mat)[0]
        blended = 0.88 * sims + 0.12 * self.df["Quality_Score"].to_numpy(dtype=np.float32)

        mask = np.ones(len(self.df), dtype=bool)
        mask[seed_pos] = False
        mask &= (self.df["Canonical_Brand"] != seed_row["Canonical_Brand"]).to_numpy()
        if same_city:
            mask &= (self.df["City_Clean"] == seed_row["City_Clean"]).to_numpy()

        cand = np.where(mask)[0]
        ordered = cand[np.argsort(-blended[cand])]
        top_idx = self._select_top_indices(ordered, top_k=top_k, diverse_brands=True)

        res = self.df.iloc[top_idx][
            ["Restaurant ID", "Restaurant Name", "City_Clean", "Cuisines_Clean", "Price range", "Aggregate rating", "Votes"]
        ].copy()
        res = res.rename(columns={"City_Clean": "City", "Cuisines_Clean": "Cuisines"})
        res["Content_Similarity"] = np.round(sims[top_idx], 4)
        res["Final_Ranking_Score"] = np.round(blended[top_idx], 4)
        # Keep the original field as a compatibility alias for existing API consumers.
        res["Similarity"] = res["Content_Similarity"]
        res.insert(0, "Rank", range(1, len(res) + 1))
        return seed_row, res.reset_index(drop=True)

    def save(self, artifact_dir: str | Path) -> Path:
        """Serialize fitted preprocessors, neural models, embeddings & integrity manifest.

        Security notice: `sklearn_pipeline.joblib` and `catalog.pkl` use Python/joblib
        serialization and must ONLY be loaded from trusted local sources after SHA-256
        manifest verification via `load()`.
        """
        import keras
        import torch

        assert self.df is not None and self.X_all is not None and self.Z_torch is not None and self.Z_keras is not None
        out = Path(artifact_dir)
        out.mkdir(parents=True, exist_ok=True)

        artifact_files = ARTIFACT_FILENAMES

        # Save tabular & preprocessing objects
        self.df.to_pickle(out / "catalog.pkl")
        joblib.dump(
            {
                "artifact_version": ARTIFACT_SCHEMA_VERSION,
                "random_state": self.random_state,
                "min_city_freq": self.min_city_freq,
                "split_strategy": self.split_strategy,
                "audit": self.audit,
                "stat_preprocessor": self.stat_preprocessor,
                "feature_space": self.feature_space,
                "kmeans_model": self.kmeans_model,
                "cluster_silhouette": self.cluster_silhouette,
            },
            out / "sklearn_pipeline.joblib",
        )
        np.savez_compressed(
            out / "arrays.npz",
            train_idx=self.train_idx,
            val_idx=self.val_idx,
            X_all=self.X_all,
            X_train=self.X_train,
            X_val=self.X_val,
            Z_torch=self.Z_torch,
            Z_keras=self.Z_keras,
            keras_pred_quality=self.keras_pred_quality,
            keras_pred_price=self.keras_pred_price,
            pca_2d=self.pca_2d,
        )
        torch.save(self.neural_artifacts["torch_model"].state_dict(), out / "pytorch_autoencoder.pt")
        self.neural_artifacts["keras_model"].save(out / "keras_model.keras")
        self.neural_artifacts["keras_embedder"].save(out / "keras_embedder.keras")

        file_checksums = {
            fname: compute_file_sha256(out / fname)
            for fname in artifact_files
        }
        environment_meta = {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": str(np.__version__),
            "pandas": str(pd.__version__),
            "scikit_learn": str(sklearn.__version__),
            "scipy": str(scipy.__version__),
            "joblib": str(joblib.__version__),
            "torch": str(torch.__version__),
            "keras": str(keras.__version__),
            "keras_backend": str(keras.backend.backend()),
        }

        meta = {
            "artifact_version": ARTIFACT_SCHEMA_VERSION,
            "dataset_sha256": self.dataset_sha256,
            "random_state": self.random_state,
            "min_city_freq": self.min_city_freq,
            "split_strategy": self.split_strategy,
            "input_dim": int(self.neural_artifacts["input_dim"]),
            "keras_backend": self.neural_artifacts["keras_backend"],
            "environment": environment_meta,
            "file_checksums": file_checksums,
            "torch_train_seconds": float(self.neural_artifacts["torch_train_seconds"]),
            "keras_train_seconds": float(self.neural_artifacts["keras_train_seconds"]),
            "keras_val_recon_mse": float(self.neural_artifacts["keras_val_recon_mse"]),
            "keras_val_rmse": float(self.neural_artifacts["keras_val_rmse"]),
            "keras_val_r2": float(self.neural_artifacts["keras_val_r2"]),
            "keras_val_spearman": float(self.neural_artifacts["keras_val_spearman"]),
            "keras_price_masked_input_rmse": float(self.neural_artifacts["keras_price_masked_input_rmse"]),
            "keras_price_masked_input_mae": float(self.neural_artifacts["keras_price_masked_input_mae"]),
            "keras_price_eval_condition": self.neural_artifacts["keras_price_eval_condition"],
            "partial_query_mask_patterns": int(self.neural_artifacts["partial_query_mask_patterns"]),
            "partial_query_mask_views_per_row": int(self.neural_artifacts["partial_query_mask_views_per_row"]),
            "torch_history": self.neural_artifacts["torch_history"],
            "keras_history": self.neural_artifacts["keras_history"],
        }
        (out / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, artifact_dir: str | Path) -> "RestaurantRecommenderSystem":
        """Load versioned, checksum-verified recommender artifacts without retraining.

        Security notice: Only load artifact bundles from trusted local directories.
        Verifies `artifact_version == ARTIFACT_SCHEMA_VERSION` and all SHA-256 file
        checksums in `metadata.json` prior to deserializing any pickle or joblib objects.
        """
        import keras
        import torch

        art = Path(artifact_dir)
        meta_path = art / "metadata.json"
        if not meta_path.exists():
            raise ValueError(f"Missing metadata.json in artifact directory: {art}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        found_ver = meta.get("artifact_version")
        if found_ver != ARTIFACT_SCHEMA_VERSION:
            raise ValueError(
                f"Incompatible artifact_version {found_ver!r}; expected {ARTIFACT_SCHEMA_VERSION!r}."
            )

        checksums = meta.get("file_checksums")
        if not isinstance(checksums, dict) or set(checksums) != set(ARTIFACT_FILENAMES):
            raise ValueError(
                "Artifact checksum manifest must cover exactly the required bundle files."
            )
        for fname, expected_sha in checksums.items():
            fpath = art / fname
            if not fpath.exists():
                raise ValueError(f"Artifact file missing from bundle: {fpath}")
            actual_sha = compute_file_sha256(fpath)
            if actual_sha != expected_sha:
                raise ValueError(
                    f"Checksum mismatch for '{fname}': expected {expected_sha}, got {actual_sha}."
                )

        # Optional authenticity check, performed before any pickle/joblib deserialization.
        signing_key = os.environ.get("RESTAURANT_ARTIFACT_SIGNING_KEY")
        require_signature = os.environ.get("RESTAURANT_ARTIFACT_REQUIRE_SIGNATURE", "").strip().lower() in {
            "1", "true", "yes"
        }
        has_signature = "signature" in meta
        if signing_key:
            verify_manifest_signature(meta, signing_key)
        elif require_signature or has_signature:
            raise ValueError(
                "Artifact manifest signature verification is required, but "
                "RESTAURANT_ARTIFACT_SIGNING_KEY is not configured."
            )

        bundle = joblib.load(art / "sklearn_pipeline.joblib")
        if bundle.get("artifact_version") != ARTIFACT_SCHEMA_VERSION:
            raise ValueError("Incompatible pipeline bundle artifact_version.")
        arrays = np.load(art / "arrays.npz")

        sys_obj = cls(
            random_state=int(bundle["random_state"]),
            min_city_freq=int(bundle["min_city_freq"]),
            split_strategy=str(bundle.get("split_strategy", "stratified_item")),
        )
        sys_obj.dataset_sha256 = meta["dataset_sha256"]
        sys_obj.df = pd.read_pickle(art / "catalog.pkl")
        sys_obj.df, name_encoding_audit = repair_restaurant_names(sys_obj.df)
        brand_source = sys_obj.df["Restaurant Name"].where(
            sys_obj.df["Restaurant_Name_Encoding_Status"] != "unresolved_fallback",
            sys_obj.df["Restaurant_Name_Raw"],
        )
        sys_obj.df["Canonical_Brand"] = brand_source.apply(extract_canonical_brand)
        sys_obj.df["Normalized_Brand"] = sys_obj.df["Canonical_Brand"]
        sys_obj.audit = {**bundle["audit"], **name_encoding_audit}
        sys_obj.stat_preprocessor = bundle["stat_preprocessor"]
        sys_obj.feature_space = bundle["feature_space"]
        sys_obj.kmeans_model = bundle["kmeans_model"]
        sys_obj.cluster_silhouette = bundle["cluster_silhouette"]

        sys_obj.train_idx = arrays["train_idx"]
        sys_obj.val_idx = arrays["val_idx"]
        sys_obj.X_all = arrays["X_all"]
        sys_obj.X_train = arrays["X_train"]
        sys_obj.X_val = arrays["X_val"]
        sys_obj.Z_torch = arrays["Z_torch"]
        sys_obj.Z_keras = arrays["Z_keras"]
        sys_obj.keras_pred_quality = arrays["keras_pred_quality"]
        sys_obj.keras_pred_price = arrays["keras_pred_price"]
        sys_obj.pca_2d = arrays["pca_2d"]

        torch_model = _build_denoising_autoencoder(int(meta["input_dim"]), latent_dim=32)
        torch_model.load_state_dict(torch.load(art / "pytorch_autoencoder.pt", map_location="cpu", weights_only=True))
        torch_model.eval()

        keras_model = keras.models.load_model(art / "keras_model.keras")
        keras_embedder = keras.models.load_model(art / "keras_embedder.keras")

        sys_obj.neural_artifacts = {
            "input_dim": int(meta["input_dim"]),
            "keras_backend": meta["keras_backend"],
            "environment": meta.get("environment", {}),
            "torch_model": torch_model,
            "keras_model": keras_model,
            "keras_embedder": keras_embedder,
            "torch_history": meta["torch_history"],
            "keras_history": meta["keras_history"],
            "torch_train_seconds": meta["torch_train_seconds"],
            "keras_train_seconds": meta["keras_train_seconds"],
            "keras_val_recon_mse": meta["keras_val_recon_mse"],
            "keras_val_rmse": meta["keras_val_rmse"],
            "keras_val_r2": meta["keras_val_r2"],
            "keras_val_spearman": meta["keras_val_spearman"],
            "keras_price_masked_input_rmse": meta["keras_price_masked_input_rmse"],
            "keras_price_masked_input_mae": meta["keras_price_masked_input_mae"],
            "keras_price_eval_condition": meta["keras_price_eval_condition"],
            "partial_query_mask_patterns": int(meta["partial_query_mask_patterns"]),
            "partial_query_mask_views_per_row": int(meta["partial_query_mask_views_per_row"]),
        }
        return sys_obj


@dataclass
class SampleScenario:
    """Named user test case for quantitative preference-alignment inspection."""

    name: str
    description: str
    prefs: UserPreferences


def default_user_scenarios() -> list[SampleScenario]:
    """Seven diverse, realistic user preference test cases (using explicit strict constraints)."""
    return [
        SampleScenario(
            name="Budget Pizza & Italian (New Delhi)",
            description="Mid-budget Italian/Pizza diner in New Delhi requiring online delivery",
            prefs=UserPreferences(
                cuisines=["Italian", "Pizza"],
                price_range=2,
                city="New Delhi",
                online_delivery=True,
                strict_city=True,
                strict_services=True,
            ),
        ),
        SampleScenario(
            name="Fine Dining Japanese & Sushi",
            description="Upscale Japanese & Sushi diner seeking table reservations",
            prefs=UserPreferences(
                cuisines=["Japanese", "Sushi"],
                price_range=4,
                table_booking=True,
            ),
        ),
        SampleScenario(
            name="Cozy Cafe & Desserts (Gurgaon)",
            description="Casual Cafe, Bakery & Desserts hangout in Gurgaon",
            prefs=UserPreferences(
                cuisines=["Cafe", "Bakery", "Desserts"],
                price_range=2,
                city="Gurgaon",
                strict_city=True,
            ),
        ),
        SampleScenario(
            name="North Indian & Mughlai Family Dinner",
            description="Upper mid-range North Indian & Mughlai with table booking in New Delhi",
            prefs=UserPreferences(
                cuisines=["North Indian", "Mughlai"],
                price_range=3,
                city="New Delhi",
                table_booking=True,
                strict_city=True,
            ),
        ),
        SampleScenario(
            name="Quick Budget South Indian & Street Food",
            description="Affordable South Indian & Street Food with online delivery",
            prefs=UserPreferences(
                cuisines=["South Indian", "Street Food"],
                price_range=1,
                online_delivery=True,
            ),
        ),
        SampleScenario(
            name="London Indian, British & Italian Dining",
            description="Upper mid-range Indian, British & Italian restaurants in London",
            prefs=UserPreferences(
                cuisines=["Indian", "British", "Italian"],
                price_range=3,
                city="London",
                strict_city=True,
            ),
        ),
        SampleScenario(
            name="Niche Turkish Kebab & Döner",
            description="Specialty Turkish Kebab, Grill & Döner preference",
            prefs=UserPreferences(
                cuisines=["Kebab", "Döner", "Turkish"],
                price_range=2,
            ),
        ),
    ]


def _dcg_at_k(relevances: list[float]) -> float:
    return float(sum(rel / np.log2(idx + 2) for idx, rel in enumerate(relevances)))


def evaluate_recommender_models(
    system: RestaurantRecommenderSystem,
    scenarios: list[SampleScenario] | None = None,
    k: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Protocol A — Offline Preference Alignment & Consistency Audit across sample personas.

    Important Scientific Disclosure:
    Dataset .csv has no real user click, booking, or post-recommendation feedback logs.
    Therefore `Cuisine_Hit_Rate@K` measures query self-consistency (preference alignment),
    and `Proxy_NDCG@K` evaluates ranking against an internally defined rule-based proxy
    score over catalog attributes—NOT empirical conversion or true user satisfaction.
    See `evaluate_heldout_generalization` for held-out masked validation retrieval.
    """
    assert system.df is not None and system.X_all is not None
    scenarios = scenarios or default_user_scenarios()
    models = ["popularity", "simple_tfidf", "sklearn", "pytorch", "keras"]

    per_query_rows: list[dict[str, Any]] = []
    sl = system.feature_space.slices_
    id_to_pos = {int(rid): pos for pos, rid in enumerate(system.df["Restaurant ID"])}

    for model_name in models:
        recommended_ids: set[int] = set()
        for sc in scenarios:
            recs = system.recommend(sc.prefs, top_k=k, model=model_name)
            if len(recs) == 0:
                continue
            recommended_ids.update(recs["Restaurant ID"].astype(int).tolist())

            req_cuisines = {c.lower() for c in _parse_cuisine_pref(sc.prefs.cuisines)}
            target_price = _mean_price_pref(sc.prefs.price_range)
            req_od = _normalize_bool_pref(sc.prefs.online_delivery)
            req_tb = _normalize_bool_pref(sc.prefs.table_booking)

            hits, jaccards, p_exact, p_tol1, srv_matches, city_matches, rels = [], [], [], [], [], [], []
            for _, row in recs.iterrows():
                item_cuisines = {c.strip().lower() for c in str(row["Cuisines"]).split(",") if c.strip()}
                overlap = req_cuisines & item_cuisines
                hit = 1.0 if overlap else 0.0
                jacc = len(overlap) / max(len(req_cuisines | item_cuisines), 1)
                hits.append(hit)
                jaccards.append(jacc)

                if target_price is not None:
                    diff = abs(float(row["Price range"]) - float(target_price))
                    p_exact.append(1.0 if diff == 0 else 0.0)
                    p_tol1.append(1.0 if diff <= 1.0 else 0.0)
                    price_rel = max(0.0, 1.0 - diff / 3.0)
                else:
                    price_rel = 1.0

                srv_checks = []
                if req_od is not None:
                    item_od = 1.0 if str(row["Has Online delivery"]).lower() == "yes" else 0.0
                    srv_checks.append(1.0 if item_od == req_od else 0.0)
                if req_tb is not None:
                    item_tb = 1.0 if str(row["Has Table booking"]).lower() == "yes" else 0.0
                    srv_checks.append(1.0 if item_tb == req_tb else 0.0)
                srv_score = float(np.mean(srv_checks)) if srv_checks else 1.0
                if srv_checks:
                    srv_matches.append(srv_score)

                if sc.prefs.city:
                    city_matches.append(1.0 if str(row["City"]).lower() == sc.prefs.city.lower() else 0.0)

                qual_rel = float(row["Bayesian_Rating"]) / 5.0
                graded_rel = 1.5 * hit + 0.75 * price_rel + 0.45 * srv_score + 0.30 * qual_rel
                rels.append(graded_rel)

            # Internal rule-based ideal DCG over eligible pool (clearly labeled Proxy_NDCG)
            eligible_mask = system._apply_filters(sc.prefs)
            pool_df = system.df.loc[eligible_mask]
            ideal_rels: list[float] = []
            for _, prow in pool_df.iterrows():
                ic = {c.strip().lower() for c in str(prow["Cuisines_Clean"]).split(",") if c.strip()}
                ihit = 1.0 if (req_cuisines & ic) else 0.0
                ip = max(0.0, 1.0 - abs(float(prow["Price range"]) - float(target_price)) / 3.0) if target_price is not None else 1.0
                isrv = []
                if req_od is not None:
                    isrv.append(1.0 if prow["Online_Delivery_Bin"] == req_od else 0.0)
                if req_tb is not None:
                    isrv.append(1.0 if prow["Table_Booking_Bin"] == req_tb else 0.0)
                isrv_s = float(np.mean(isrv)) if isrv else 1.0
                ideal_rels.append(1.5 * ihit + 0.75 * ip + 0.45 * isrv_s + 0.30 * float(prow["Bayesian_Rating"]) / 5.0)
            ideal_sorted = sorted(ideal_rels, reverse=True)[:k]
            proxy_ndcg = _dcg_at_k(rels) / max(_dcg_at_k(ideal_sorted), 1e-8)

            pos_list = [id_to_pos[int(rid)] for rid in recs["Restaurant ID"]]
            c_slice = slice(sl["cuisine_exact"].start, sl["price"].stop)
            sub_mat = system.X_all[pos_list, c_slice]
            sim_mat = cosine_similarity(sub_mat)
            ild = float(1.0 - np.mean(sim_mat[np.triu_indices(len(pos_list), k=1)])) if len(pos_list) > 1 else 0.0

            per_query_rows.append({
                "Model": model_name,
                "Scenario": sc.name,
                f"Cuisine_Hit_Rate@{k}": float(np.mean(hits)),
                f"Cuisine_Jaccard@{k}": float(np.mean(jaccards)),
                f"Price_Exact@{k}": float(np.mean(p_exact)) if p_exact else np.nan,
                f"Price_Within1@{k}": float(np.mean(p_tol1)) if p_tol1 else np.nan,
                f"Service_Match@{k}": float(np.mean(srv_matches)) if srv_matches else np.nan,
                f"City_Match@{k}": float(np.mean(city_matches)) if city_matches else np.nan,
                f"Mean_Rating@{k}": float(recs["Aggregate rating"].mean()),
                f"Mean_Bayes_Rating@{k}": float(recs["Bayesian_Rating"].mean()),
                f"Proxy_NDCG@{k}": float(proxy_ndcg),
                f"Diversity_ILD@{k}": ild,
                "Unique_Catalog_Items": len(recommended_ids),
            })

    detail_df = pd.DataFrame(per_query_rows)
    summary_df = (
        detail_df.groupby("Model", as_index=False)
        .agg({
            f"Cuisine_Hit_Rate@{k}": "mean",
            f"Cuisine_Jaccard@{k}": "mean",
            f"Price_Exact@{k}": "mean",
            f"Price_Within1@{k}": "mean",
            f"Service_Match@{k}": "mean",
            f"Mean_Rating@{k}": "mean",
            f"Mean_Bayes_Rating@{k}": "mean",
            f"Proxy_NDCG@{k}": "mean",
            f"Diversity_ILD@{k}": "mean",
            "Unique_Catalog_Items": "max",
        })
        .sort_values(f"Proxy_NDCG@{k}", ascending=False)
        .reset_index(drop=True)
    )
    summary_df["Catalog_Coverage_%"] = (100.0 * summary_df["Unique_Catalog_Items"] / len(system.df)).round(2)
    return summary_df, detail_df


def evaluate_partial_query_patterns(
    system: RestaurantRecommenderSystem,
    k: int = 10,
) -> pd.DataFrame:
    """Compare sklearn and neural results on cuisine-only, price-only, location-only, service-only, and mixed queries.

    This is a deterministic stress check over five representative query patterns, not a held-out
    estimate of user preference or model superiority. ``TopK_Jaccard_vs_ScikitLearn`` reports
    recommendation overlap, while ``Criteria_Match_Rate`` reports direct catalog-attribute matches.
    """
    assert system.df is not None
    if k < 1:
        raise ValueError("k must be >= 1.")
    scenarios = [
        ("cuisine_only", UserPreferences(cuisines=["Italian"])),
        ("price_only", UserPreferences(price_range=2)),
        ("location_only", UserPreferences(city="New Delhi", country_code=1)),
        ("service_only", UserPreferences(online_delivery=True)),
        (
            "mixed",
            UserPreferences(
                cuisines=["North Indian"],
                price_range=2,
                city="New Delhi",
                country_code=1,
                online_delivery=True,
            ),
        ),
    ]
    model_names = ("sklearn", "pytorch", "keras")
    rows: list[dict[str, Any]] = []
    for pattern_name, prefs in scenarios:
        requested_cuisines = {c.casefold() for c in _parse_cuisine_pref(prefs.cuisines)}
        requested_prices = (
            set(prefs.price_range)
            if isinstance(prefs.price_range, (list, tuple, set))
            else ({prefs.price_range} if prefs.price_range is not None else set())
        )
        for model_name in model_names:
            recs = system.recommend(prefs, top_k=k, model=model_name)
            matched = 0
            possible = 0
            for _, restaurant in recs.iterrows():
                if requested_cuisines:
                    item_cuisines = {
                        item.strip().casefold()
                        for item in str(restaurant["Cuisines"]).split(",")
                        if item.strip()
                    }
                    matched += int(bool(requested_cuisines & item_cuisines))
                    possible += 1
                if requested_prices:
                    matched += int(int(restaurant["Price range"]) in requested_prices)
                    possible += 1
                if prefs.city or prefs.country_code is not None:
                    location_match = True
                    if prefs.city:
                        location_match &= str(restaurant["City"]).casefold() == prefs.city.casefold()
                    if prefs.country_code is not None:
                        location_match &= (
                            str(restaurant["Country_Name"]) == COUNTRY_CODE_MAP[int(prefs.country_code)]
                        )
                    matched += int(location_match)
                    possible += 1
                for pref_field, column in (
                    ("online_delivery", "Has Online delivery"),
                    ("table_booking", "Has Table booking"),
                ):
                    wanted = _normalize_bool_pref(getattr(prefs, pref_field), pref_field)
                    if wanted is not None:
                        observed = str(restaurant[column]).strip().casefold() == "yes"
                        matched += int(observed == wanted)
                        possible += 1
            rows.append(
                {
                    "Query_Pattern": pattern_name,
                    "Model": model_name,
                    "Returned_Count": int(len(recs)),
                    f"Criteria_Match_Rate@{k}": float(matched / possible) if possible else 0.0,
                    f"Mean_Rating@{k}": float(recs["Aggregate rating"].mean()) if len(recs) else 0.0,
                    "TopK_Restaurant_IDs": tuple(recs["Restaurant ID"].astype(int).tolist()),
                }
            )

    comparison = pd.DataFrame(rows)
    sklearn_ids = {
        pattern: set(row["TopK_Restaurant_IDs"])
        for pattern, row in comparison[comparison["Model"] == "sklearn"].set_index("Query_Pattern").iterrows()
    }
    overlap_values: list[float] = []
    for _, row in comparison.iterrows():
        rec_ids = set(row["TopK_Restaurant_IDs"])
        reference = sklearn_ids[str(row["Query_Pattern"])]
        union = rec_ids | reference
        overlap_values.append(float(len(rec_ids & reference) / len(union)) if union else 1.0)
    comparison[f"TopK_Jaccard_vs_ScikitLearn@{k}"] = overlap_values
    numeric = comparison.select_dtypes(include=[np.number]).to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise RuntimeError("Partial-query comparison produced non-finite metrics.")
    return comparison.drop(columns="TopK_Restaurant_IDs")


def _mean_and_ci95(values: list[float]) -> tuple[float, float]:
    """Compute sample mean and 95% confidence interval half-width cleanly."""
    if not values:
        raise ValueError("Cannot compute summary statistics from empty evaluation samples.")
    arr = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(arr)):
        raise RuntimeError("Non-finite value encountered during evaluation.")
    mean_v = float(np.mean(arr))
    if len(arr) <= 1:
        return mean_v, 0.0
    half_ci = float(1.96 * np.std(arr, ddof=1) / np.sqrt(len(arr)))
    return mean_v, half_ci


def _cluster_bootstrap_ci95(
    values: list[float] | np.ndarray,
    clusters: list[str] | np.ndarray,
    *,
    n_resamples: int = 2000,
    random_state: int = 42,
) -> tuple[float, float]:
    """Return query-weighted mean and conservative 95% half-width from a cluster bootstrap."""
    arr = np.asarray(values, dtype=float).reshape(-1)
    labels = np.asarray(clusters, dtype=str).reshape(-1)
    if len(arr) == 0 or len(arr) != len(labels):
        raise ValueError("Cluster-bootstrap values and labels must have the same non-zero length.")
    if not np.isfinite(arr).all():
        raise RuntimeError("Non-finite value encountered during cluster bootstrap.")
    unique, inverse = np.unique(labels, return_inverse=True)
    if len(unique) < 2:
        raise ValueError("Cluster bootstrap requires at least two distinct Canonical_Brand groups.")
    if n_resamples < 100:
        raise ValueError("n_resamples must be at least 100 for a stable 95% interval.")
    sums = np.bincount(inverse, weights=arr)
    counts = np.bincount(inverse)
    rng = np.random.default_rng(random_state)
    sampled_groups = rng.integers(0, len(unique), size=(n_resamples, len(unique)))
    resampled_means = sums[sampled_groups].sum(axis=1) / counts[sampled_groups].sum(axis=1)
    mean_value = float(arr.mean())
    lower, upper = np.quantile(resampled_means, [0.025, 0.975])
    half_width = float(max(mean_value - lower, upper - mean_value))
    return mean_value, half_width


def _select_balanced_cuisine_cues(
    cuisine_lists: list[list[str]],
    anchor_ids: list[int],
    *,
    random_state: int,
) -> list[str]:
    """Choose one cuisine cue per anchor with deterministic, order-independent balancing.

    Anchors are processed in stable Restaurant ID order. Cuisine tags are normalized,
    deduplicated, and sorted before selection, so source tag ordering cannot determine
    the revealed cue. At each step, the least-used eligible cue is selected; seeded
    random tie-breaking avoids a fixed alphabetical preference. Results are returned
    in the caller's original anchor order.
    """
    if len(cuisine_lists) != len(anchor_ids) or not cuisine_lists:
        raise ValueError("Cuisine lists and anchor IDs must have the same non-zero length.")
    if len(set(int(value) for value in anchor_ids)) != len(anchor_ids):
        raise ValueError("Anchor IDs must be unique for deterministic cue selection.")

    rng = np.random.default_rng(random_state)
    cue_counts: dict[str, int] = {}
    selected: list[str | None] = [None] * len(anchor_ids)
    stable_order = sorted(range(len(anchor_ids)), key=lambda index: int(anchor_ids[index]))

    for index in stable_order:
        tags = sorted({str(tag).strip().casefold() for tag in cuisine_lists[index] if str(tag).strip()})
        if len(tags) < 2:
            raise ValueError("Every Protocol B anchor must contain at least two distinct cuisine tags.")
        least_used = min(cue_counts.get(tag, 0) for tag in tags)
        candidates = [tag for tag in tags if cue_counts.get(tag, 0) == least_used]
        cue = candidates[int(rng.integers(0, len(candidates)))]
        selected[index] = cue
        cue_counts[cue] = cue_counts.get(cue, 0) + 1

    return [str(value) for value in selected]


def evaluate_heldout_generalization(
    system: RestaurantRecommenderSystem,
    n_queries: int = 80,
    k: int = 10,
    min_queries: int = 10,
) -> pd.DataFrame:
    """Protocol B — Non-Circular, Country-Consistent Held-Out Validation Retrieval.

    Constructs queries from this restricted subset of unseen held-out validation restaurants:
    at least 2 cuisine tags, `Is_Rated == 1`, `Aggregate rating >= 3.5`, and at least
    `max(2, min(k + 1, 5))` validation rows in the same country (including the anchor).
    This excludes unrated, lower-rated, and single-cuisine anchors; results therefore describe
    this eligible catalog subset, not the full restaurant population or user satisfaction.

    For each sampled anchor, the protocol:
      1. Selects one cuisine cue using a deterministic, order-independent balancing
         procedure across sampled anchors (least-used eligible cue; seeded tie-break).
         It reveals ONLY that cue + strict Country_Code, withholding all other cuisines,
         service flags, exact price range, and rating.
      2. Enforces the EXACT SAME country-scoped eligible validation candidate pool
         (`Country Code == anchor["Country Code"]`, excluding anchor) across ALL models
         (Bayesian quality/popularity baseline, simple_tfidf, sklearn, pytorch, keras).
      3. Rejects insufficient samples (`< min_queries`) and non-finite metrics, returning
         counts, eligibility disclosure, and Canonical_Brand cluster-bootstrap 95% intervals.
    """
    assert system.df is not None and system.val_idx is not None
    df_val = system.df.iloc[system.val_idx]
    val_country_counts = df_val["Country Code"].value_counts().to_dict()
    required_country_rows = max(2, min(k + 1, 5))

    eligible_anchors = df_val[
        (df_val["Cuisine_Count"] >= 2)
        & (df_val["Is_Rated"] == 1)
        & (df_val["Aggregate rating"] >= 3.5)
        & (df_val["Country Code"].map(val_country_counts).fillna(0) >= required_country_rows)
    ]
    if len(eligible_anchors) < min_queries:
        raise ValueError(
            f"Insufficient eligible held-out validation anchors ({len(eligible_anchors)} < min_queries={min_queries})."
        )

    rng = np.random.default_rng(system.random_state)
    sampled_indices = rng.choice(
        eligible_anchors.index.to_numpy(),
        size=min(n_queries, len(eligible_anchors)),
        replace=False,
    )

    val_pos_arr = np.asarray(system.val_idx, dtype=int)
    val_country_arr = system.df.iloc[val_pos_arr]["Country Code"].to_numpy(dtype=int)
    id_to_global_pos = {int(rid): i for i, rid in enumerate(system.df["Restaurant ID"])}

    # Construct anchors and identical country-scoped candidate pools once for all models.
    anchor_specs: list[tuple[pd.Series, np.ndarray]] = []
    for anchor_idx in sampled_indices:
        anchor = system.df.loc[anchor_idx]
        anchor_pos = id_to_global_pos[int(anchor["Restaurant ID"])]
        anchor_cc = int(anchor["Country Code"])
        pool_mask = (val_country_arr == anchor_cc) & (val_pos_arr != anchor_pos)
        country_pool = val_pos_arr[pool_mask]
        if len(country_pool) > 0:
            anchor_specs.append((anchor, country_pool))

    if len(anchor_specs) < min_queries:
        raise ValueError(
            f"Insufficient constructed country-consistent held-out queries ({len(anchor_specs)} < min_queries={min_queries})."
        )

    selected_cues = _select_balanced_cuisine_cues(
        [list(anchor["Cuisine_List"]) for anchor, _ in anchor_specs],
        [int(anchor["Restaurant ID"]) for anchor, _ in anchor_specs],
        random_state=system.random_state,
    )
    query_specs: list[tuple[pd.Series, UserPreferences, np.ndarray, str]] = []
    for (anchor, country_pool), cue in zip(anchor_specs, selected_cues, strict=True):
        q_prefs = UserPreferences(
            cuisines=[cue],
            country_code=int(anchor["Country Code"]),
            strict_country=True,
            diverse_brands=True,
        )
        query_specs.append((anchor, q_prefs, country_pool, cue))

    query_brand_labels = np.asarray([str(anchor["Canonical_Brand"]) for anchor, _, _, _ in query_specs])
    eligible_brand_count = int(eligible_anchors["Canonical_Brand"].nunique())
    sampled_brand_count = int(np.unique(query_brand_labels).size)

    models = ["popularity", "simple_tfidf", "sklearn", "pytorch", "keras"]
    rows: list[dict[str, Any]] = []
    query_metrics: dict[str, dict[str, list[float]]] = {}

    for model_name in models:
        recalls, any_hidden_hits, cue_hits, cooccur_hits, price_hits, ratings, pool_sizes = (
            [], [], [], [], [], [], []
        )
        for anchor, q_prefs, country_pool, selected_cue in query_specs:
            cuisines = anchor["Cuisine_List"]
            given_lower = str(selected_cue).strip().casefold()
            withheld_cuisines = {
                str(c).strip().casefold() for c in cuisines
                if str(c).strip() and str(c).strip().casefold() != given_lower
            }

            recs = system.recommend(
                q_prefs,
                top_k=k,
                model=model_name,
                candidate_indices=country_pool,
            )
            if len(recs) == 0:
                raise RuntimeError(
                    f"Model '{model_name}' returned 0 results on non-empty country pool (size={len(country_pool)})."
                )
            if not (recs["Country_Name"] == anchor["Country_Name"]).all():
                raise AssertionError(f"Country leakage detected in '{model_name}' Protocol B results.")

            rec_cuisines_all: set[str] = set()
            item_hidden_hit = 0.0
            item_cue_hit = 0.0
            item_cooccur_hit = 0.0
            for c_str in recs["Cuisines"]:
                c_set = {c.strip().casefold() for c in str(c_str).split(",") if c.strip()}
                rec_cuisines_all.update(c_set)
                has_cue = given_lower in c_set
                has_hidden = bool(c_set & withheld_cuisines)
                if has_cue:
                    item_cue_hit += 1.0
                if has_hidden:
                    item_hidden_hit += 1.0
                if has_cue and has_hidden:
                    item_cooccur_hit += 1.0

            recalls.append(len(rec_cuisines_all & withheld_cuisines) / len(withheld_cuisines))
            any_hidden_hits.append(item_hidden_hit / len(recs))
            cue_hits.append(item_cue_hit / len(recs))
            cooccur_hits.append(item_cooccur_hit / len(recs))
            price_hits.append(float((recs["Price range"] == anchor["Price range"]).mean()))
            ratings.append(float(recs["Aggregate rating"].mean()))
            pool_sizes.append(float(len(country_pool)))

        query_metrics[model_name] = {"cooccurring_twin": cooccur_hits}

        metric_vectors = {
            "cue": cue_hits,
            "recall": recalls,
            "hidden_hit": any_hidden_hits,
            "cooccurring_twin": cooccur_hits,
            "hidden_price": price_hits,
            "rating": ratings,
        }
        metric_stats: dict[str, tuple[float, float]] = {}
        for metric_index, (metric_name, values) in enumerate(metric_vectors.items()):
            metric_stats[metric_name] = _cluster_bootstrap_ci95(
                values,
                query_brand_labels,
                random_state=system.random_state + (len(rows) + 1) * 1009 + metric_index,
            )
        m_cue, ci_cue = metric_stats["cue"]
        m_rec, ci_rec = metric_stats["recall"]
        m_hid, ci_hid = metric_stats["hidden_hit"]
        m_coo, ci_coo = metric_stats["cooccurring_twin"]
        m_prc, ci_prc = metric_stats["hidden_price"]
        m_rat, ci_rat = metric_stats["rating"]

        rows.append({
            "Model": model_name,
            "Ranking_Strategy": RANKING_STRATEGIES[model_name],
            "Heldout_Queries": len(query_specs),
            "Eligible_Anchors": int(len(eligible_anchors)),
            "Eligible_Brands": eligible_brand_count,
            "Sampled_Brands": sampled_brand_count,
            "Cue_Unique_Count": int(len(set(selected_cues))),
            "Cue_Min_Count": int(min({cue: selected_cues.count(cue) for cue in set(selected_cues)}.values())),
            "Cue_Max_Count": int(max({cue: selected_cues.count(cue) for cue in set(selected_cues)}.values())),
            "Cue_Distribution": json.dumps(
                {cue: selected_cues.count(cue) for cue in sorted(set(selected_cues))},
                ensure_ascii=False,
                sort_keys=True,
            ),
            "Cue_Selection_Method": "least-used eligible cuisine; seeded tie-break; stable Restaurant ID order",
            "Anchor_Eligibility": PROTOCOL_B_ANCHOR_CRITERIA.format(
                required_country_rows=required_country_rows
            ),
            "CI_Method": PROTOCOL_B_CI_METHOD,
            "Mean_Pool_Size": float(np.mean(pool_sizes)),
            f"Cue_Match_Rate@{k}": m_cue,
            f"Cue_Match_CI95@{k}": ci_cue,
            f"Withheld_Cuisine_Recall@{k}": m_rec,
            f"Withheld_Recall_CI95@{k}": ci_rec,
            f"Hidden_Cuisine_Hit_Rate@{k}": m_hid,
            f"Hidden_Cuisine_Hit_CI95@{k}": ci_hid,
            f"Cooccurring_Twin_Rate@{k}": m_coo,
            f"Cooccurring_Twin_CI95@{k}": ci_coo,
            f"Hidden_Price_Exact@{k}": m_prc,
            f"Hidden_Price_Exact_CI95@{k}": ci_prc,
            f"Val_Mean_Rating@{k}": m_rat,
            f"Val_Mean_Rating_CI95@{k}": ci_rat,
        })

    baseline_labels = {
        "popularity": "Popularity",
        "simple_tfidf": "SimpleTFIDF",
        "sklearn": "ScikitLearn",
    }
    for model_index, row in enumerate(rows):
        model_name = str(row["Model"])
        model_values = np.asarray(query_metrics[model_name]["cooccurring_twin"], dtype=float)
        for baseline_index, (baseline_name, baseline_label) in enumerate(baseline_labels.items()):
            baseline_values = np.asarray(query_metrics[baseline_name]["cooccurring_twin"], dtype=float)
            paired_deltas = model_values - baseline_values
            delta_mean, delta_ci95 = _cluster_bootstrap_ci95(
                paired_deltas,
                query_brand_labels,
                random_state=system.random_state + 10000 + model_index * 101 + baseline_index,
            )
            row[f"Cooccurring_Twin_Delta_vs_{baseline_label}@{k}"] = delta_mean
            row[f"Cooccurring_Twin_Delta_CI95_vs_{baseline_label}@{k}"] = delta_ci95

    out_df = pd.DataFrame(rows).sort_values(f"Cooccurring_Twin_Rate@{k}", ascending=False).reset_index(drop=True)
    numeric_values = out_df.select_dtypes(include=[np.number]).to_numpy(dtype=float)
    if not np.isfinite(numeric_values).all():
        raise RuntimeError("Protocol B evaluation produced non-finite metrics.")
    return out_df


def compare_item_vs_brand_disjoint(
    csv_path: str | Path | None = None,
    epochs: int = 15,
    random_state: int = 42,
    n_queries: int = 60,
    k: int = 10,
) -> pd.DataFrame:
    """Compare item-level stratified generalization vs. unseen-brand cold-start split."""
    rows: list[dict[str, Any]] = []
    for strategy in ("stratified_item", "brand_disjoint"):
        sys_split = RestaurantRecommenderSystem(
            random_state=random_state,
            split_strategy=strategy,
        ).fit(csv_path=csv_path, epochs=epochs)
        heldout_df = evaluate_heldout_generalization(sys_split, n_queries=n_queries, k=k, min_queries=10)
        for _, r in heldout_df.iterrows():
            rows.append({
                "Split_Strategy": strategy,
                "Train_Rows": sys_split.audit["train_rows"],
                "Val_Rows": sys_split.audit["val_rows"],
                "Brand_Overlap_Train_Val": sys_split.audit["brand_overlap_train_val"],
                "Model": r["Model"],
                "Heldout_Queries": int(r["Heldout_Queries"]),
                f"Cue_Match_Rate@{k}": float(r[f"Cue_Match_Rate@{k}"]),
                f"Withheld_Cuisine_Recall@{k}": float(r[f"Withheld_Cuisine_Recall@{k}"]),
                f"Cooccurring_Twin_Rate@{k}": float(r[f"Cooccurring_Twin_Rate@{k}"]),
                f"Val_Mean_Rating@{k}": float(r[f"Val_Mean_Rating@{k}"]),
                "Keras_Val_Quality_RMSE": float(sys_split.neural_artifacts["keras_val_rmse"]),
            })
    return pd.DataFrame(rows)


def evaluate_seed_stability(
    csv_path: str | Path | None = None,
    seeds: tuple[int, ...] = (42, 7, 123),
    epochs: int = 15,
    n_queries: int = 50,
    k: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Measure multi-seed reproducibility across training splits & random initializations."""
    per_seed_rows: list[dict[str, Any]] = []
    for seed in seeds:
        sys_seed = RestaurantRecommenderSystem(random_state=seed).fit(csv_path=csv_path, epochs=epochs)
        prot_a, _ = evaluate_recommender_models(sys_seed, k=k)
        prot_b = evaluate_heldout_generalization(sys_seed, n_queries=n_queries, k=k, min_queries=10)
        merged = prot_a.merge(prot_b, on="Model")
        for _, r in merged.iterrows():
            per_seed_rows.append({
                "Seed": int(seed),
                "Model": str(r["Model"]),
                f"Cuisine_Hit_Rate@{k}": float(r[f"Cuisine_Hit_Rate@{k}"]),
                f"Proxy_NDCG@{k}": float(r[f"Proxy_NDCG@{k}"]),
                f"Cooccurring_Twin_Rate@{k}": float(r[f"Cooccurring_Twin_Rate@{k}"]),
                f"Withheld_Cuisine_Recall@{k}": float(r[f"Withheld_Cuisine_Recall@{k}"]),
                f"Val_Mean_Rating@{k}": float(r[f"Val_Mean_Rating@{k}"]),
            })
    raw_df = pd.DataFrame(per_seed_rows)
    agg_df = (
        raw_df.groupby("Model", as_index=False)
        .agg({
            f"Cuisine_Hit_Rate@{k}": ["mean", "std"],
            f"Proxy_NDCG@{k}": ["mean", "std"],
            f"Cooccurring_Twin_Rate@{k}": ["mean", "std"],
            f"Withheld_Cuisine_Recall@{k}": ["mean", "std"],
            f"Val_Mean_Rating@{k}": ["mean", "std"],
        })
    )
    agg_df.columns = [
        "Model" if col[0] == "Model" else f"{col[0]}_{col[1]}"
        for col in agg_df.columns
    ]
    return agg_df.fillna(0.0).reset_index(drop=True), raw_df


def benchmark_inference_latency(
    system: RestaurantRecommenderSystem,
    scenarios: list[SampleScenario] | None = None,
    k: int = 10,
    warmup_runs: int = 2,
    repeats: int = 10,
) -> pd.DataFrame:
    """Measure reliable query inference latency (warm-up + repeated mean, median, p95)."""
    scenarios = scenarios or default_user_scenarios()
    models = ["popularity", "simple_tfidf", "sklearn", "pytorch", "keras"]
    rows: list[dict[str, Any]] = []

    for model_name in models:
        # Warm-up passes (important for PyTorch/Keras execution caches)
        for _ in range(warmup_runs):
            for sc in scenarios:
                system.recommend(sc.prefs, top_k=k, model=model_name)

        timings_ms: list[float] = []
        for _ in range(repeats):
            for sc in scenarios:
                t0 = time.perf_counter()
                system.recommend(sc.prefs, top_k=k, model=model_name)
                timings_ms.append((time.perf_counter() - t0) * 1000.0)

        arr = np.asarray(timings_ms, dtype=float)
        rows.append({
            "Model": model_name,
            "Samples": int(len(arr)),
            "Mean_Latency_ms": float(np.mean(arr)),
            "Median_Latency_ms": float(np.median(arr)),
            "P95_Latency_ms": float(np.percentile(arr, 95)),
            "Min_Latency_ms": float(np.min(arr)),
        })
    return pd.DataFrame(rows).sort_values("Median_Latency_ms").reset_index(drop=True)


def prior_strength_sensitivity(
    system: RestaurantRecommenderSystem,
    prior_ms: list[float] | None = None,
    top_n: int = 100,
) -> pd.DataFrame:
    """Assess ranking stability of Bayesian_Rating across alternative prior strengths m."""
    assert system.df_clean is not None and system.train_idx is not None
    prior_ms = prior_ms or [10.0, 30.0, 60.0, 120.0, 250.0]

    df_train_det = system.df_clean.iloc[system.train_idx]
    base_prep = StatisticalPreprocessor(prior_m_override=None).fit(df_train_det)
    base_df = base_prep.transform(system.df_clean)
    base_scores = base_df["Bayesian_Rating"].to_numpy()
    base_top = set(np.argsort(-base_scores)[:top_n].tolist())

    rows: list[dict[str, Any]] = []
    for m_val in prior_ms:
        prep = StatisticalPreprocessor(prior_m_override=m_val).fit(df_train_det)
        alt_df = prep.transform(system.df_clean)
        alt_scores = alt_df["Bayesian_Rating"].to_numpy()
        alt_top = set(np.argsort(-alt_scores)[:top_n].tolist())
        rho = float(spearmanr(base_scores, alt_scores).statistic)
        rows.append({
            "Prior_m": float(m_val),
            "Baseline_Median_m": float(base_prep.vote_prior_m_),
            "Spearman_Rank_Corr": rho,
            f"Top_{top_n}_Overlap_%": 100.0 * len(base_top & alt_top) / float(top_n),
            "Rated_Mean_C": float(prep.rated_mean_),
        })
    return pd.DataFrame(rows)


def _parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Task 2 Restaurant Recommender CLI")
    parser.add_argument("--csv", type=str, default=None, help="Path to Dataset .csv")
    parser.add_argument("--epochs", type=int, default=20, help="Neural training epochs")
    parser.add_argument("--save-dir", type=str, default=None, help="Directory to save model artifacts")
    parser.add_argument("--load-dir", type=str, default=None, help="Load pre-trained artifacts instead of fitting")
    parser.add_argument("--benchmark", action="store_true", help="Run full evaluation, held-out, latency & sensitivity suites")
    parser.add_argument("--model", type=str, default="sklearn", choices=["popularity", "simple_tfidf", "sklearn", "pytorch", "keras"])
    parser.add_argument("--cuisines", type=str, default="Italian, Pizza", help="Comma-separated preferred cuisines")
    parser.add_argument("--price-range", type=int, default=2, help="Preferred price tier (1-4)")
    parser.add_argument("--max-cost", type=float, default=None, help="Optional monetary ceiling for cost for two")
    parser.add_argument("--budget-currency", type=str, default=None, help="Source currency label within --country-code")
    parser.add_argument("--country-code", type=int, default=None, help="Country code required for monetary budget filters")
    parser.add_argument("--allow-estimated-cost", action="store_true", help="Permit imputed-cost rows when filtering max_cost")
    parser.add_argument("--city", type=str, default="New Delhi", help="Preferred city")
    parser.add_argument("--strict-city", action="store_true", help="Require exact city match")
    parser.add_argument("--strict-country", action="store_true", help="Require exact country_code match")
    parser.add_argument("--online-delivery", action="store_true", help="Prefer online delivery")
    parser.add_argument("--strict-services", action="store_true", help="Strictly enforce service flags")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results to display")
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = _parse_cli_args()

    if args.load_dir:
        rec_sys = RestaurantRecommenderSystem.load(args.load_dir)
    else:
        rec_sys = RestaurantRecommenderSystem(random_state=42).fit(csv_path=args.csv, epochs=args.epochs)
        if args.save_dir:
            saved_path = rec_sys.save(args.save_dir)
            print(f"Saved model artifacts to: {saved_path}")

    print("\n=== Dataset Preprocessing & Split Audit ===")
    for k_audit, v_audit in rec_sys.audit.items():
        print(f"  {k_audit}: {v_audit}")

    if args.benchmark or not args.load_dir:
        summary, _ = evaluate_recommender_models(rec_sys, k=10)
        print("\n=== Protocol A: Persona Preference Alignment (Note: Proxy_NDCG@10 uses internal rule oracle) ===")
        print(summary.round(4).to_string(index=False))

        heldout = evaluate_heldout_generalization(rec_sys, n_queries=60, k=10)
        print("\n=== Protocol B: Country-Consistent Held-Out Masked-Cuisine Retrieval (Top-10 w/ 95% CI) ===")
        print(heldout.round(4).to_string(index=False))

        split_cmp = compare_item_vs_brand_disjoint(csv_path=args.csv, epochs=args.epochs, random_state=42, n_queries=40, k=10)
        print("\n=== Item-Level vs. Brand-Disjoint Cold-Start Generalization ===")
        print(split_cmp.round(4).to_string(index=False))

        seed_agg, _ = evaluate_seed_stability(csv_path=args.csv, seeds=(42, 7, 123), epochs=args.epochs, n_queries=40, k=10)
        print("\n=== Multi-Seed Stability (Seeds: 42, 7, 123) ===")
        print(seed_agg.round(4).to_string(index=False))

        lat = benchmark_inference_latency(rec_sys, k=10, warmup_runs=2, repeats=8)
        print("\n=== Warmed Inference Latency Benchmark (ms) ===")
        print(lat.round(3).to_string(index=False))

        sens = prior_strength_sensitivity(rec_sys)
        print("\n=== Bayesian Rating Prior Strength Sensitivity ===")
        print(sens.round(4).to_string(index=False))

    query_prefs = UserPreferences(
        cuisines=args.cuisines,
        price_range=args.price_range,
        max_cost=args.max_cost,
        budget_currency=args.budget_currency,
        country_code=args.country_code,
        allow_estimated_cost=args.allow_estimated_cost,
        city=args.city,
        online_delivery=True if args.online_delivery else None,
        strict_city=args.strict_city or (args.city == "New Delhi"),
        strict_country=args.strict_country,
        strict_services=args.strict_services,
    )
    print(f"\n=== Top-{args.top_k} Recommendations ({args.model}) ===")
    recs_df = rec_sys.recommend(query_prefs, top_k=args.top_k, model=args.model)
    print(recs_df.to_string(index=False))
