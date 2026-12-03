"""Content-Based Restaurant Recommendation System (Task 2 — Cognifyz ML).

Provides data preprocessing, feature engineering, multi-criteria user preference
modeling, and four benchmarked recommendation engines:
1. Popularity Baseline
2. Scikit-Learn Weighted Multi-Criteria TF-IDF Cosine Engine (+ KMeans/PCA)
3. PyTorch Denoising Representation Autoencoder (32-D latent embeddings)
4. TensorFlow / Keras Neural Content-Preference & Quality Network
"""

from __future__ import annotations

import importlib.util
import logging
import os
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

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import mean_squared_error, r2_score, silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

logger = logging.getLogger(__name__)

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

# Verified UTF-8 replacement character fixes present in Dataset .csv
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
        "Could not locate dataset CSV. Tried: "
        + ", ".join(str(c) for c in candidates)
    )


def _clean_cuisine_string(value: Any) -> str:
    """Normalize a comma-separated cuisine string and fix encoding artifacts."""
    if pd.isna(value) or not str(value).strip():
        return "Unspecified"
    parts = [p.strip() for p in str(value).split(",") if p.strip()]
    cleaned = [CUISINE_FIXES.get(p, p).replace("\ufffd", "") for p in parts]
    return ", ".join(cleaned) if cleaned else "Unspecified"


def _split_cuisines(text: str) -> list[str]:
    """Tokenizer for exact cuisine phrases (preserves multi-word tags)."""
    return [token.strip().lower() for token in str(text).split(",") if token.strip()]


def preprocess_restaurants(
    df_raw: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean, impute, and engineer content features without dropping valid records.

    Returns:
        Tuple of (preprocessed DataFrame, structured preprocessing audit dict).
    """
    df = df_raw.copy()
    n_rows = len(df)
    exact_dups = int(df.duplicated().sum())
    id_dups = int(df["Restaurant ID"].duplicated().sum())

    # 1. Clean corrupted UTF-8 replacement tokens and whitespace
    for col in ["Restaurant Name", "City", "Address", "Locality", "Locality Verbose", "Currency"]:
        df[col] = df[col].astype(str).str.strip()

    df["City_Clean"] = df["City"].replace(CITY_FIXES).str.replace("\ufffd", "", regex=False)
    df["Currency_Clean"] = df["Currency"].replace(CURRENCY_FIXES)
    df["Country_Name"] = df["Country Code"].map(COUNTRY_CODE_MAP).fillna("Other")

    # 2. Missingness flags before imputation (preserves information per ML best practices)
    df["Cuisines_Missing"] = df["Cuisines"].isna().astype(int)
    df["Is_Rated"] = (df["Aggregate rating"] > 0).astype(int)
    df["Cost_Was_Zero"] = (df["Average Cost for two"] <= 0).astype(int)
    df["Coords_Valid"] = ((df["Latitude"] != 0) & (df["Longitude"] != 0)).astype(int)

    # 3. Impute Cuisines without dropping the 9 valid US restaurants
    n_missing_cuisines = int(df["Cuisines_Missing"].sum())
    df["Cuisines_Clean"] = df["Cuisines"].apply(_clean_cuisine_string)
    df["Cuisine_List"] = df["Cuisines_Clean"].apply(
        lambda s: [c.strip() for c in s.split(",") if c.strip()]
    )
    df["Primary_Cuisine"] = df["Cuisine_List"].apply(lambda lst: lst[0])
    df["Cuisine_Count"] = df["Cuisine_List"].apply(len)

    # 4. Impute 0-cost anomalies using median non-zero cost in (Country Code, Price range)
    positive_costs = df[df["Average Cost for two"] > 0]
    group_cost_medians = (
        positive_costs.groupby(["Country Code", "Price range"])["Average Cost for two"]
        .median()
        .to_dict()
    )
    country_cost_medians = (
        positive_costs.groupby("Country Code")["Average Cost for two"].median().to_dict()
    )
    global_cost_median = float(positive_costs["Average Cost for two"].median())

    def _impute_cost(row: pd.Series) -> float:
        if row["Average Cost for two"] > 0:
            return float(row["Average Cost for two"])
        key = (row["Country Code"], row["Price range"])
        if key in group_cost_medians:
            return float(group_cost_medians[key])
        return float(country_cost_medians.get(row["Country Code"], global_cost_median))

    df["Cost_Imputed"] = df.apply(_impute_cost, axis=1)

    # 5. Impute (0, 0) coordinates using valid city centroid (fallback to country centroid)
    valid_geo = df[df["Coords_Valid"] == 1]
    city_geo = valid_geo.groupby("City_Clean")[["Latitude", "Longitude"]].median().to_dict("index")
    country_geo = valid_geo.groupby("Country Code")[["Latitude", "Longitude"]].median().to_dict("index")
    df["Latitude_Clean"] = df["Latitude"].astype(float)
    df["Longitude_Clean"] = df["Longitude"].astype(float)
    invalid_geo_mask = df["Coords_Valid"] == 0
    for idx in df.index[invalid_geo_mask]:
        city = df.at[idx, "City_Clean"]
        cc = df.at[idx, "Country Code"]
        coords = city_geo.get(city) or country_geo.get(cc)
        if coords:
            df.at[idx, "Latitude_Clean"] = float(coords["Latitude"])
            df.at[idx, "Longitude_Clean"] = float(coords["Longitude"])

    # 6. Within-currency normalized cost (essential because 12 currencies are on different scales)
    df["Log_Cost"] = np.log1p(df["Cost_Imputed"])
    currency_stats = df.groupby("Currency_Clean")["Log_Cost"].agg(["mean", "std"]).fillna(0.0)
    df["Cost_Within_Currency_Z"] = df.apply(
        lambda r: (
            (r["Log_Cost"] - currency_stats.loc[r["Currency_Clean"], "mean"])
            / currency_stats.loc[r["Currency_Clean"], "std"]
            if currency_stats.loc[r["Currency_Clean"], "std"] > 1e-8
            else 0.0
        ),
        axis=1,
    )
    df["Cost_Percentile"] = df.groupby("Currency_Clean")["Cost_Imputed"].rank(pct=True)

    # 7. Binary encoding for dining services & normalized brand name for diversity deduplication
    df["Table_Booking_Bin"] = (df["Has Table booking"].str.strip().str.lower() == "yes").astype(float)
    df["Online_Delivery_Bin"] = (df["Has Online delivery"].str.strip().str.lower() == "yes").astype(float)
    df["Normalized_Brand"] = (
        df["Restaurant Name"]
        .str.lower()
        .str.replace(r"[^a-z0-9]+", " ", regex=True)
        .str.strip()
    )

    # 8. Bayesian credibility-weighted rating & popularity score
    rated_mask = df["Is_Rated"] == 1
    rated_mean = float(df.loc[rated_mask, "Aggregate rating"].mean())
    vote_prior_m = float(df.loc[rated_mask, "Votes"].median())

    df["Effective_Rating"] = np.where(rated_mask, df["Aggregate rating"], rated_mean)
    v = df["Votes"].astype(float)
    df["Bayesian_Rating"] = (v / (v + vote_prior_m)) * df["Effective_Rating"] + (
        vote_prior_m / (v + vote_prior_m)
    ) * rated_mean
    df["Log_Votes"] = np.log1p(v)

    # Scale Bayesian_Rating & Log_Votes into [0, 1] for quality scoring
    r_min, r_max = float(df["Bayesian_Rating"].min()), float(df["Bayesian_Rating"].max())
    v_max = float(df["Log_Votes"].max())
    norm_bayes = (df["Bayesian_Rating"] - r_min) / max(r_max - r_min, 1e-8)
    norm_votes = df["Log_Votes"] / max(v_max, 1e-8)
    df["Quality_Score"] = 0.80 * norm_bayes + 0.20 * norm_votes
    df["Price_Norm"] = (df["Price range"].astype(float) - 1.0) / 3.0

    # Identify constant / zero-variance columns to exclude from modeling
    constant_cols = [col for col in df_raw.columns if df_raw[col].nunique(dropna=False) <= 1]

    audit = {
        "n_rows": n_rows,
        "n_raw_cols": df_raw.shape[1],
        "exact_duplicates": exact_dups,
        "duplicate_ids": id_dups,
        "missing_cuisines_imputed": n_missing_cuisines,
        "zero_rating_unrated_count": int((df["Is_Rated"] == 0).sum()),
        "zero_cost_imputed": int(df["Cost_Was_Zero"].sum()),
        "zero_coords_imputed": int((df["Coords_Valid"] == 0).sum()),
        "rated_mean": rated_mean,
        "vote_prior_m": vote_prior_m,
        "constant_columns_excluded": constant_cols,
        "unique_cuisines": int(df["Cuisine_List"].explode().nunique()),
        "unique_cities": int(df["City_Clean"].nunique()),
        "unique_countries": int(df["Country Code"].nunique()),
    }
    return df, audit


@dataclass
class UserPreferences:
    """Structured user criteria for content-based restaurant recommendation."""

    cuisines: list[str] | str | None = None
    price_range: int | list[int] | None = None
    max_cost: float | None = None
    city: str | None = None
    country_code: int | None = None
    online_delivery: bool | str | None = None
    table_booking: bool | str | None = None
    min_rating: float = 0.0
    strict_city: bool = False
    strict_services: bool = False
    diverse_brands: bool = True
    weights: dict[str, float] = field(
        default_factory=lambda: {
            "cuisine": 0.40,
            "price": 0.18,
            "service": 0.12,
            "location": 0.12,
            "quality": 0.18,
        }
    )


def _normalize_bool_pref(val: bool | str | None) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    s = str(val).strip().lower()
    if s in {"yes", "true", "1", "y"}:
        return 1.0
    if s in {"no", "false", "0", "n"}:
        return 0.0
    return None


def _parse_cuisine_pref(cuisines: list[str] | str | None) -> list[str]:
    if cuisines is None:
        return []
    if isinstance(cuisines, str):
        return [c.strip() for c in cuisines.split(",") if c.strip()]
    return [str(c).strip() for c in cuisines if str(c).strip()]


def _mean_price_pref(price_range: int | list[int] | None) -> float | None:
    if price_range is None:
        return None
    if isinstance(price_range, (list, tuple, set)):
        vals = [float(p) for p in price_range]
        return float(np.mean(vals)) if vals else None
    return float(price_range)


class ContentFeatureSpace:
    """Encodes restaurant records and partial user preference queries into a shared feature space."""

    def __init__(self, top_n_cities: int = 40) -> None:
        self.top_n_cities = top_n_cities
        self.top_cities_: set[str] = set()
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
        self.slices_: dict[str, slice] = {}
        self.n_features_: int = 0

    def _group_city(self, cities: pd.Series) -> pd.Series:
        return cities.where(cities.isin(self.top_cities_), "Other_City")

    def fit(self, df_train: pd.DataFrame) -> "ContentFeatureSpace":
        """Fit encoders strictly on training data to prevent any leakage."""
        self.top_cities_ = set(df_train["City_Clean"].value_counts().head(self.top_n_cities).index)
        self.exact_tfidf.fit(df_train["Cuisines_Clean"])
        self.word_tfidf.fit(df_train["Cuisines_Clean"])

        loc_df = pd.DataFrame({
            "City_Grp": self._group_city(df_train["City_Clean"]).astype(str),
            "Country_Code": df_train["Country Code"].astype(str),
        })
        self.loc_encoder.fit(loc_df)
        self.num_scaler.fit(df_train[["Price_Norm", "Cost_Percentile"]])

        d_exact = len(self.exact_tfidf.get_feature_names_out())
        d_word = len(self.word_tfidf.get_feature_names_out())
        d_price = 2
        d_service = 2
        d_loc = len(self.loc_encoder.get_feature_names_out())

        offset = 0
        self.slices_ = {}
        for name, dim in [
            ("cuisine_exact", d_exact),
            ("cuisine_word", d_word),
            ("price", d_price),
            ("service", d_service),
            ("location", d_loc),
        ]:
            self.slices_[name] = slice(offset, offset + dim)
            offset += dim
        self.n_features_ = offset
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform restaurant dataframe into unified L2-friendly dense feature matrix."""
        x_exact = self.exact_tfidf.transform(df["Cuisines_Clean"]).toarray().astype(np.float32)
        x_word = self.word_tfidf.transform(df["Cuisines_Clean"]).toarray().astype(np.float32)
        x_price = self.num_scaler.transform(df[["Price_Norm", "Cost_Percentile"]]).astype(np.float32)
        x_service = df[["Table_Booking_Bin", "Online_Delivery_Bin"]].to_numpy(dtype=np.float32)

        loc_df = pd.DataFrame({
            "City_Grp": self._group_city(df["City_Clean"]).astype(str),
            "Country_Code": df["Country Code"].astype(str),
        })
        x_loc = self.loc_encoder.transform(loc_df).astype(np.float32)
        # Scale location one-hot so unit norm stays balanced with cuisine/price blocks
        x_loc = x_loc / np.sqrt(2.0)

        return np.hstack([x_exact, 0.35 * x_word, x_price, x_service, x_loc]).astype(np.float32)

    def fit_transform(self, df_train: pd.DataFrame) -> np.ndarray:
        self.fit(df_train)
        return self.transform(df_train)

    def encode_query(self, prefs: UserPreferences) -> tuple[np.ndarray, dict[str, bool]]:
        """Project UserPreferences into the exact feature space + active criterion mask."""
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

        target_price = _mean_price_pref(prefs.price_range)
        if target_price is not None:
            p_norm = np.clip((target_price - 1.0) / 3.0, 0.0, 1.0)
            # Map price tier 1..4 to approximate percentile [0.23, 0.62, 0.85, 0.96]
            p_pct = np.clip((target_price - 0.5) / 4.0, 0.05, 0.98)
            q[self.slices_["price"]] = np.array([p_norm, p_pct], dtype=np.float32)
            active["price"] = True

        tb = _normalize_bool_pref(prefs.table_booking)
        od = _normalize_bool_pref(prefs.online_delivery)
        if tb is not None or od is not None:
            q[self.slices_["service"]] = np.array(
                [tb if tb is not None else 0.5, od if od is not None else 0.5],
                dtype=np.float32,
            )
            active["service"] = True

        if prefs.city or prefs.country_code is not None:
            city_val = prefs.city if (prefs.city and prefs.city in self.top_cities_) else "Other_City"
            cc_val = str(prefs.country_code) if prefs.country_code is not None else "UNKNOWN"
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
    """Train both PyTorch Denoising Autoencoder and Keras/TensorFlow Dual-Head Encoder."""
    import keras
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset

    np.random.seed(seed)
    torch.manual_seed(seed)
    keras.utils.set_random_seed(seed)

    input_dim = X_train.shape[1]

    # --- 1. PyTorch Denoising Representation Autoencoder ---
    class DenoisingContentAutoencoder(nn.Module):
        def __init__(self, in_dim: int, latent_dim: int = 32) -> None:
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(in_dim, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(256, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Linear(128, latent_dim),
            )
            self.decoder = nn.Sequential(
                nn.Linear(latent_dim, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Linear(128, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Linear(256, in_dim),
            )

        def encode(self, x: torch.Tensor) -> torch.Tensor:
            z = self.encoder(x)
            return F.normalize(z, p=2, dim=-1)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            z = self.encode(x)
            recon = self.decoder(z)
            return recon, z

    def _mask_random_blocks(batch_x: torch.Tensor) -> torch.Tensor:
        """Simulate partial user preference queries during training by masking optional blocks."""
        noisy = batch_x.clone()
        bsz = noisy.size(0)
        for blk in ["price", "service", "location"]:
            sl = slices[blk]
            drop_mask = (torch.rand(bsz, 1, device=noisy.device) < 0.35).float()
            noisy[:, sl] = noisy[:, sl] * (1.0 - drop_mask)
        return noisy

    torch_model = DenoisingContentAutoencoder(input_dim, latent_dim=32)
    optimizer = torch.optim.AdamW(torch_model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train)),
        batch_size=256,
        shuffle=True,
    )
    x_val_t = torch.from_numpy(X_val)

    # Emphasize cuisine fidelity over sparse location one-hot dimensions during reconstruction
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
            noisy_xb = _mask_random_blocks(xb)
            recon, _ = torch_model(noisy_xb)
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

    # --- 2. Keras (TensorFlow/Torch Backend) Multi-Task Content & Quality Network ---
    # Reconstructs full content profile (cuisines + price + service + location) AND predicts quality/price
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
        loss={
            "recon_head": "mse",
            "quality_head": "mse",
            "price_head": "mse",
        },
        loss_weights={
            "recon_head": 1.0,
            "quality_head": 0.12,
            "price_head": 0.12,
        },
    )

    # Create partially masked training inputs so Keras handles partial user queries natively
    rng = np.random.default_rng(seed)
    X_train_masked = X_train.copy()
    for blk in ["price", "service", "location"]:
        sl = slices[blk]
        mask_rows = rng.random(len(X_train_masked)) < 0.30
        X_train_masked[mask_rows, sl] = 0.0

    # Up-weight cuisine columns in reconstruction target slightly by scaling target & output?
    # Keep targets exact X_train/X_val for honest MSE reporting!
    t1 = time.perf_counter()
    hist = keras_model.fit(
        X_train_masked,
        {"recon_head": X_train, "quality_head": y_train_qual, "price_head": y_train_price},
        validation_data=(
            X_val,
            {"recon_head": X_val, "quality_head": y_val_qual, "price_head": y_val_price},
        ),
        epochs=epochs,
        batch_size=256,
        verbose=0,
    )
    keras_train_s = time.perf_counter() - t1

    _, val_pred_qual, _ = keras_model.predict(X_val, verbose=0)
    keras_val_rmse = float(np.sqrt(mean_squared_error(y_val_qual, val_pred_qual.ravel())))
    keras_val_r2 = float(r2_score(y_val_qual, val_pred_qual.ravel()))

    return {
        "torch_model": torch_model,
        "torch_history": torch_history,
        "torch_train_seconds": torch_train_s,
        "keras_model": keras_model,
        "keras_embedder": keras_embedder,
        "keras_history": {k: [float(v) for v in vals] for k, vals in hist.history.items()},
        "keras_train_seconds": keras_train_s,
        "keras_val_rmse": keras_val_rmse,
        "keras_val_r2": keras_val_r2,
    }


class RestaurantRecommenderSystem:
    """Unified multi-model content-based restaurant recommender."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.df_raw: pd.DataFrame | None = None
        self.df: pd.DataFrame | None = None
        self.audit: dict[str, Any] = {}
        self.feature_space = ContentFeatureSpace(top_n_cities=40)
        self.X_all: np.ndarray | None = None
        self.X_train: np.ndarray | None = None
        self.X_val: np.ndarray | None = None
        self.train_idx: np.ndarray | None = None
        self.val_idx: np.ndarray | None = None
        self.Z_torch: np.ndarray | None = None
        self.Z_keras: np.ndarray | None = None
        self.keras_pred_quality: np.ndarray | None = None
        self.neural_artifacts: dict[str, Any] = {}
        self.nn_index: NearestNeighbors | None = None
        self.kmeans_model: KMeans | None = None
        self.pca_2d: np.ndarray | None = None
        self.cluster_silhouette: dict[int, float] = {}

    def fit(self, csv_path: str | Path | None = None, epochs: int = 20) -> "RestaurantRecommenderSystem":
        """Load dataset, preprocess, split cleanly, fit Sklearn/PyTorch/Keras models."""
        resolved = resolve_dataset_path(csv_path)
        self.df_raw = pd.read_csv(resolved, encoding="utf-8-sig")
        self.df, self.audit = preprocess_restaurants(self.df_raw)

        # Stratified train/val split before fitting encoders & neural models (zero leakage)
        strat_col = self.df["Price range"].astype(str) + "_" + self.df["Is_Rated"].astype(str)
        idx_all = np.arange(len(self.df))
        train_idx, val_idx = train_test_split(
            idx_all,
            test_size=0.20,
            random_state=self.random_state,
            stratify=strat_col,
        )
        self.train_idx = train_idx
        self.val_idx = val_idx

        df_train = self.df.iloc[train_idx]
        df_val = self.df.iloc[val_idx]

        self.X_train = self.feature_space.fit_transform(df_train)
        self.X_val = self.feature_space.transform(df_val)
        self.X_all = self.feature_space.transform(self.df)

        # NearestNeighbors index on full content space for fast "More Like This"
        self.nn_index = NearestNeighbors(metric="cosine", algorithm="brute")
        self.nn_index.fit(self.X_all)

        # Fit neural representation models on train split, evaluate on val split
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

        # Precompute normalized latent embeddings for all 9,551 restaurants
        import torch

        torch_model = self.neural_artifacts["torch_model"]
        torch_model.eval()
        with torch.no_grad():
            self.Z_torch = torch_model.encode(torch.from_numpy(self.X_all)).numpy()

        keras_embedder = self.neural_artifacts["keras_embedder"]
        keras_model = self.neural_artifacts["keras_model"]
        self.Z_keras = keras_embedder.predict(self.X_all, verbose=0)
        _, pred_q, _ = keras_model.predict(self.X_all, verbose=0)
        self.keras_pred_quality = pred_q.ravel()

        # Fit K-Means segmentation + 2D PCA for culinary/pricing cluster analysis
        self._fit_clusters()
        return self

    def _fit_clusters(self) -> None:
        """Identify optimal restaurant segments using silhouette score and 2D PCA."""
        assert self.X_all is not None and self.df is not None
        # Cluster on core culinary + price + service + quality profile
        sl = self.feature_space.slices_
        cluster_matrix = np.hstack([
            self.X_all[:, sl["cuisine_exact"]],
            self.X_all[:, sl["price"]],
            self.X_all[:, sl["service"]],
            self.df[["Quality_Score"]].to_numpy(dtype=np.float32),
        ])
        pca = PCA(n_components=min(20, cluster_matrix.shape[1]), random_state=self.random_state)
        reduced = pca.fit_transform(cluster_matrix)
        self.pca_2d = reduced[:, :2]

        sample_idx = np.random.default_rng(self.random_state).choice(
            len(reduced), size=min(2500, len(reduced)), replace=False
        )
        best_k, best_score = 4, -1.0
        for k in range(3, 8):
            km = KMeans(n_clusters=k, n_init=10, random_state=self.random_state)
            labels = km.fit_predict(reduced)
            score = float(silhouette_score(reduced[sample_idx], labels[sample_idx]))
            self.cluster_silhouette[k] = score
            if score > best_score:
                best_score = score
                best_k = k

        self.kmeans_model = KMeans(n_clusters=best_k, n_init=10, random_state=self.random_state)
        self.df["Cluster"] = self.kmeans_model.fit_predict(reduced)
        self.df["PCA_1"] = self.pca_2d[:, 0]
        self.df["PCA_2"] = self.pca_2d[:, 1]

    def _apply_filters(self, prefs: UserPreferences) -> np.ndarray:
        """Build boolean mask for hard eligibility filters."""
        assert self.df is not None
        mask = np.ones(len(self.df), dtype=bool)
        if prefs.min_rating > 0:
            mask &= (self.df["Aggregate rating"] >= prefs.min_rating).to_numpy()
        if prefs.strict_city and prefs.city:
            mask &= (self.df["City_Clean"].str.lower() == prefs.city.strip().lower()).to_numpy()
        if prefs.country_code is not None and prefs.strict_city:
            mask &= (self.df["Country Code"] == prefs.country_code).to_numpy()
        if prefs.max_cost is not None:
            mask &= (self.df["Cost_Imputed"] <= prefs.max_cost).to_numpy()
        if prefs.strict_services:
            od = _normalize_bool_pref(prefs.online_delivery)
            tb = _normalize_bool_pref(prefs.table_booking)
            if od is not None:
                mask &= (self.df["Online_Delivery_Bin"] == od).to_numpy()
            if tb is not None:
                mask &= (self.df["Table_Booking_Bin"] == tb).to_numpy()
        return mask

    def _sklearn_scores(self, prefs: UserPreferences) -> np.ndarray:
        """Compute interpretable block-weighted cosine similarity + quality score."""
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
            total += w.get("cuisine", 0.45) * sim_c
            active_weight_sum += w.get("cuisine", 0.45)

        # 2. Price tier proximity: 1 - |price_i - price_u| / 3
        target_p = _mean_price_pref(prefs.price_range)
        if target_p is not None:
            p_diff = np.abs(self.df["Price range"].to_numpy(dtype=np.float32) - float(target_p))
            sim_p = np.clip(1.0 - p_diff / 3.0, 0.0, 1.0)
            total += w.get("price", 0.20) * sim_p
            active_weight_sum += w.get("price", 0.20)

        # 3. Service flag alignment
        tb = _normalize_bool_pref(prefs.table_booking)
        od = _normalize_bool_pref(prefs.online_delivery)
        if tb is not None or od is not None:
            srv_scores = []
            if tb is not None:
                srv_scores.append((self.df["Table_Booking_Bin"].to_numpy(dtype=np.float32) == tb).astype(np.float32))
            if od is not None:
                srv_scores.append((self.df["Online_Delivery_Bin"].to_numpy(dtype=np.float32) == od).astype(np.float32))
            sim_s = np.mean(srv_scores, axis=0)
            total += w.get("service", 0.12) * sim_s
            active_weight_sum += w.get("service", 0.12)

        # 4. Location alignment (exact city = 1.0, same country = 0.4, else 0.0)
        if prefs.city or prefs.country_code is not None:
            sim_l = np.zeros(len(self.df), dtype=np.float32)
            if prefs.country_code is not None:
                sim_l = np.where(self.df["Country Code"] == prefs.country_code, 0.4, 0.0).astype(np.float32)
            if prefs.city:
                city_match = (self.df["City_Clean"].str.lower() == prefs.city.strip().lower()).to_numpy()
                if city_match.any():
                    inferred_cc = int(self.df.loc[city_match, "Country Code"].mode().iloc[0])
                    sim_l = np.where(self.df["Country Code"] == inferred_cc, 0.4, sim_l).astype(np.float32)
                sim_l = np.where(city_match, 1.0, sim_l).astype(np.float32)
            total += w.get("location", 0.13) * sim_l
            active_weight_sum += w.get("location", 0.13)

        # 5. Quality credibility prior
        w_q = w.get("quality", 0.10)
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
        """Encode user preferences through Keras Neural Network & score with quality calibration."""
        assert self.Z_keras is not None and self.df is not None and self.keras_pred_quality is not None
        q, _ = self.feature_space.encode_query(prefs)
        keras_embedder = self.neural_artifacts["keras_embedder"]
        z_q = keras_embedder.predict(q.reshape(1, -1), verbose=0)[0]
        latent_cos = np.clip((self.Z_keras @ z_q + 1.0) / 2.0, 0.0, 1.0)
        return (
            0.80 * latent_cos
            + 0.10 * self.keras_pred_quality
            + 0.10 * self.df["Quality_Score"].to_numpy(dtype=np.float32)
        )

    def recommend(
        self,
        prefs: UserPreferences,
        top_k: int = 10,
        model: str = "sklearn",
    ) -> pd.DataFrame:
        """Return top-K recommended restaurants matching user preferences."""
        assert self.df is not None
        model_key = model.lower().strip()
        if model_key == "popularity":
            scores = self.df["Quality_Score"].to_numpy(dtype=np.float32)
        elif model_key == "sklearn":
            scores = self._sklearn_scores(prefs)
        elif model_key == "pytorch":
            scores = self._pytorch_scores(prefs)
        elif model_key == "keras":
            scores = self._keras_scores(prefs)
        else:
            raise ValueError(f"Unknown model '{model}'. Choose: popularity, sklearn, pytorch, keras.")

        eligible_mask = self._apply_filters(prefs)
        candidate_idx = np.where(eligible_mask)[0]
        if len(candidate_idx) == 0:
            # Graceful fallback if strict filters match nothing
            candidate_idx = np.arange(len(self.df))

        ordered = candidate_idx[np.argsort(-scores[candidate_idx])]

        if prefs.diverse_brands:
            seen_brands: set[str] = set()
            selected: list[int] = []
            for idx in ordered:
                brand = str(self.df.iloc[idx]["Normalized_Brand"])
                if brand not in seen_brands:
                    seen_brands.add(brand)
                    selected.append(int(idx))
                if len(selected) >= top_k:
                    break
            top_idx = selected
        else:
            top_idx = ordered[:top_k].tolist()

        cols = [
            "Restaurant ID",
            "Restaurant Name",
            "City_Clean",
            "Country_Name",
            "Cuisines_Clean",
            "Price range",
            "Average Cost for two",
            "Currency_Clean",
            "Has Table booking",
            "Has Online delivery",
            "Aggregate rating",
            "Rating text",
            "Votes",
            "Bayesian_Rating",
        ]
        res = self.df.iloc[top_idx][cols].copy()
        res = res.rename(columns={
            "City_Clean": "City",
            "Cuisines_Clean": "Cuisines",
            "Currency_Clean": "Currency",
        })
        res["Match_Score"] = np.round(scores[top_idx], 4)
        res.insert(0, "Rank", range(1, len(res) + 1))
        return res.reset_index(drop=True)

    def recommend_similar(
        self,
        restaurant_query: int | str,
        top_k: int = 5,
        model: str = "sklearn",
        same_city: bool = False,
    ) -> tuple[pd.Series, pd.DataFrame]:
        """Item-to-item 'More Like This' recommendations for a seed restaurant."""
        assert self.df is not None and self.X_all is not None and self.Z_torch is not None and self.Z_keras is not None
        if isinstance(restaurant_query, int):
            matches = self.df.index[self.df["Restaurant ID"] == restaurant_query].tolist()
        else:
            matches = self.df.index[
                self.df["Restaurant Name"].str.lower() == str(restaurant_query).strip().lower()
            ].tolist()
            if not matches:
                matches = self.df.index[
                    self.df["Restaurant Name"].str.lower().str.contains(
                        str(restaurant_query).strip().lower(), na=False, regex=False
                    )
                ].tolist()

        if not matches:
            raise ValueError(f"Seed restaurant '{restaurant_query}' not found.")

        seed_pos = int(self.df.index.get_loc(matches[0]))
        seed_row = self.df.iloc[seed_pos]

        emb_map = {
            "sklearn": self.X_all,
            "pytorch": self.Z_torch,
            "keras": self.Z_keras,
        }
        mat = emb_map.get(model.lower())
        if mat is None:
            raise ValueError("Item similarity supports: sklearn, pytorch, keras.")

        sims = cosine_similarity(mat[seed_pos : seed_pos + 1], mat)[0]
        # Combine content similarity with slight quality preference
        blended = 0.88 * sims + 0.12 * self.df["Quality_Score"].to_numpy(dtype=np.float32)

        mask = np.ones(len(self.df), dtype=bool)
        mask[seed_pos] = False
        mask &= (self.df["Normalized_Brand"] != seed_row["Normalized_Brand"]).to_numpy()
        if same_city:
            mask &= (self.df["City_Clean"] == seed_row["City_Clean"]).to_numpy()

        cand = np.where(mask)[0]
        top_idx = cand[np.argsort(-blended[cand])[:top_k]]

        res = self.df.iloc[top_idx][
            ["Restaurant ID", "Restaurant Name", "City_Clean", "Cuisines_Clean", "Price range", "Aggregate rating", "Votes"]
        ].copy()
        res = res.rename(columns={"City_Clean": "City", "Cuisines_Clean": "Cuisines"})
        res["Similarity"] = np.round(sims[top_idx], 4)
        res.insert(0, "Rank", range(1, len(res) + 1))
        return seed_row, res.reset_index(drop=True)


@dataclass
class SampleScenario:
    """Named user test case for quantitative recommender evaluation."""

    name: str
    description: str
    prefs: UserPreferences


def default_user_scenarios() -> list[SampleScenario]:
    """Seven diverse, realistic user preference test cases."""
    return [
        SampleScenario(
            name="Budget Pizza & Italian (New Delhi)",
            description="Mid-budget Italian/Pizza lover in New Delhi needing online delivery",
            prefs=UserPreferences(
                cuisines=["Italian", "Pizza"],
                price_range=2,
                city="New Delhi",
                online_delivery=True,
                strict_city=True,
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
    """Benchmark Popularity, Sklearn, PyTorch, and Keras across user scenarios."""
    assert system.df is not None and system.X_all is not None
    scenarios = scenarios or default_user_scenarios()
    models = ["popularity", "sklearn", "pytorch", "keras"]

    per_query_rows: list[dict[str, Any]] = []
    sl = system.feature_space.slices_
    id_to_pos = {int(rid): pos for pos, rid in enumerate(system.df["Restaurant ID"])}

    for model_name in models:
        recommended_ids: set[int] = set()
        for sc in scenarios:
            t0 = time.perf_counter()
            recs = system.recommend(sc.prefs, top_k=k, model=model_name)
            latency_ms = (time.perf_counter() - t0) * 1000.0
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

            # Ideal DCG from full eligible pool using the same domain relevance oracle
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
            ndcg = _dcg_at_k(rels) / max(_dcg_at_k(ideal_sorted), 1e-8)

            # Intra-List Diversity (1 - avg pairwise cosine similarity on cuisine+price block)
            pos_list = [id_to_pos[int(rid)] for rid in recs["Restaurant ID"]]
            c_slice = slice(sl["cuisine_exact"].start, sl["price"].stop)
            sub_mat = system.X_all[pos_list, c_slice]
            sim_mat = cosine_similarity(sub_mat)
            if len(pos_list) > 1:
                tri_upper = sim_mat[np.triu_indices(len(pos_list), k=1)]
                ild = float(1.0 - np.mean(tri_upper))
            else:
                ild = 0.0

            per_query_rows.append({
                "Model": model_name,
                "Scenario": sc.name,
                f"Cuisine_Hit@{k}": float(np.mean(hits)),
                f"Cuisine_Jaccard@{k}": float(np.mean(jaccards)),
                f"Price_Exact@{k}": float(np.mean(p_exact)) if p_exact else np.nan,
                f"Price_Within1@{k}": float(np.mean(p_tol1)) if p_tol1 else np.nan,
                f"Service_Match@{k}": float(np.mean(srv_matches)) if srv_matches else np.nan,
                f"City_Match@{k}": float(np.mean(city_matches)) if city_matches else np.nan,
                f"Mean_Rating@{k}": float(recs["Aggregate rating"].mean()),
                f"Mean_Bayes_Rating@{k}": float(recs["Bayesian_Rating"].mean()),
                f"NDCG@{k}": float(ndcg),
                f"Diversity_ILD@{k}": ild,
                "Latency_ms": latency_ms,
                "Unique_Catalog_Items": len(recommended_ids),
            })

    detail_df = pd.DataFrame(per_query_rows)
    summary_df = (
        detail_df.groupby("Model", as_index=False)
        .agg({
            f"Cuisine_Hit@{k}": "mean",
            f"Cuisine_Jaccard@{k}": "mean",
            f"Price_Exact@{k}": "mean",
            f"Price_Within1@{k}": "mean",
            f"Service_Match@{k}": "mean",
            f"Mean_Rating@{k}": "mean",
            f"Mean_Bayes_Rating@{k}": "mean",
            f"NDCG@{k}": "mean",
            f"Diversity_ILD@{k}": "mean",
            "Latency_ms": "mean",
            "Unique_Catalog_Items": "max",
        })
        .sort_values(f"NDCG@{k}", ascending=False)
        .reset_index(drop=True)
    )
    summary_df["Catalog_Coverage_%"] = (
        100.0 * summary_df["Unique_Catalog_Items"] / len(system.df)
    ).round(2)
    return summary_df, detail_df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    rec_sys = RestaurantRecommenderSystem(random_state=42).fit(epochs=15)
    print("\n=== Dataset Preprocessing Audit ===")
    for k_audit, v_audit in rec_sys.audit.items():
        print(f"  {k_audit}: {v_audit}")

    summary, _ = evaluate_recommender_models(rec_sys, k=10)
    print("\n=== Benchmark Summary (Top-10 across 7 User Personas) ===")
    print(summary.round(4).to_string(index=False))

    demo_prefs = UserPreferences(
        cuisines=["Italian", "Pizza"],
        price_range=2,
        city="New Delhi",
        online_delivery=True,
        strict_city=True,
    )
    print("\n=== Sample Top-5 Recommendations: Budget Pizza & Italian in New Delhi ===")
    print(rec_sys.recommend(demo_prefs, top_k=5, model="sklearn").to_string(index=False))
