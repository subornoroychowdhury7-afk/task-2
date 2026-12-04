"""Optional Streamlit UI backed by a verified, prebuilt recommender bundle."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

os.environ.setdefault("KERAS_BACKEND", "torch")

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from demo_app import handle_recommend_payload  # noqa: E402
from restaurant_recommender import (  # noqa: E402
    COUNTRY_CODE_MAP,
    RANKING_STRATEGIES,
    RestaurantRecommenderSystem,
)

ROOT_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR_ENV = "RESTAURANT_RECOMMENDER_ARTIFACT_DIR"
MODEL_LABELS = {
    "Scikit-Learn weighted cosine": "sklearn",
    "PyTorch autoencoder": "pytorch",
    "Keras multi-task network": "keras",
    "Simple cuisine TF-IDF baseline": "simple_tfidf",
    "Bayesian quality/popularity baseline": "popularity",
}
TRI_STATE_PREFERENCES: dict[str, bool | None] = {"Any": None, "Yes": True, "No": False}


def resolve_artifact_dir() -> Path:
    """Resolve the trusted bundle path without training a model at app startup."""
    configured = Path(os.environ.get(ARTIFACT_DIR_ENV, "artifacts"))
    if not configured.is_absolute():
        configured = ROOT_DIR / configured
    return configured.resolve()


@st.cache_resource(show_spinner="Verifying and loading the saved recommender bundle...")
def load_recommender(artifact_dir: str) -> RestaurantRecommenderSystem:
    """Cache one checksum-verified recommender instance for this app process."""
    return RestaurantRecommenderSystem.load(artifact_dir)


def build_recommendation_payload(
    *,
    cuisines: list[str] | None = None,
    price_tier: int | None = None,
    max_cost: float | None = None,
    budget_currency: str | None = None,
    city: str | None = None,
    country_code: int | None = None,
    online_delivery: bool | None = None,
    table_booking: bool | None = None,
    strict_city: bool = False,
    strict_country: bool = False,
    strict_services: bool = False,
    allow_estimated_cost: bool = False,
    diverse_brands: bool = True,
    model: str = "sklearn",
    top_k: int = 10,
) -> dict[str, Any]:
    """Convert the UI selections to the same strictly validated request used by the REST API."""
    return {
        "cuisines": cuisines or None,
        "price_range": price_tier,
        "max_cost": max_cost if max_cost is not None and max_cost > 0 else None,
        "budget_currency": budget_currency,
        "city": city,
        "country_code": country_code,
        "online_delivery": online_delivery,
        "table_booking": table_booking,
        "strict_city": strict_city,
        "strict_country": strict_country,
        "strict_services": strict_services,
        "allow_estimated_cost": allow_estimated_cost,
        "diverse_brands": diverse_brands,
        "model": model,
        "top_k": top_k,
        "relax_on_empty": False,
    }


def run_recommendation_query(
    system: RestaurantRecommenderSystem,
    payload: dict[str, Any],
) -> tuple[int, dict[str, Any]]:
    """Run a UI request through the shared API validation and recommendation path."""
    return handle_recommend_payload(system, payload)


def _catalog_cuisines(system: RestaurantRecommenderSystem) -> list[str]:
    assert system.df is not None
    tags: set[str] = set()
    for value in system.df["Cuisine_List"]:
        if isinstance(value, (list, tuple, set)):
            tags.update(str(item).strip() for item in value if str(item).strip())
        elif isinstance(value, str):
            tags.update(part.strip() for part in value.split(",") if part.strip())
    return sorted(tags, key=str.casefold)


def main() -> None:
    st.set_page_config(page_title="Cognifyz Restaurant Recommender", layout="wide")
    st.title("Restaurant Recommendation Prototype")
    st.caption("Cognifyz Technologies | Task 2 | Content-based restaurant search")

    artifact_dir = resolve_artifact_dir()
    try:
        system = load_recommender(str(artifact_dir))
    except Exception as exc:  # noqa: BLE001 - display a controlled setup error in the UI
        st.error(f"The verified recommender bundle could not be loaded: {type(exc).__name__}: {exc}")
        st.code("python scripts/build_artifacts.py --output artifacts", language="bash")
        st.caption(
            "The app does not train models on startup. Deploy all six files from a trusted, "
            "checksum-verified artifact bundle."
        )
        st.stop()

    assert system.df is not None
    df = system.df
    countries = sorted(
        (int(code) for code in df["Country Code"].dropna().unique()),
        key=lambda code: COUNTRY_CODE_MAP.get(code, str(code)),
    )
    currencies = sorted(str(value) for value in df["Currency_Clean"].dropna().unique())

    st.write(
        "Choose cuisine, price, location, and service preferences. Strict filters return no rows "
        "when the catalog has no exact match."
    )
    first, second, third = st.columns(3)
    with first:
        cuisine_choices = st.multiselect("Cuisines", options=_catalog_cuisines(system))
        price_tier = st.selectbox(
            "Price tier",
            options=[None, 1, 2, 3, 4],
            format_func=lambda value: "Any tier" if value is None else f"Tier {value}",
        )
        max_cost_input = st.number_input(
            "Maximum cost for two (0 = no budget)", min_value=0.0, value=0.0, step=100.0,
            key="max_cost",
        )
        budget_currency = st.selectbox(
            "Budget currency",
            options=["", *currencies],
            format_func=lambda value: "Select a currency" if value == "" else value,
            help="Required whenever a maximum budget is entered.",
            key="budget_currency",
        )
        allow_estimated_cost = st.checkbox(
            "Allow estimated prices when original cost is unknown", value=False
        )

    with second:
        country_code = st.selectbox(
            "Country",
            options=[None, *countries],
            format_func=lambda code: "Any country" if code is None else COUNTRY_CODE_MAP.get(code, str(code)),
        )
        if country_code is None:
            city_source = df["City_Clean"]
        else:
            city_source = df.loc[df["Country Code"] == country_code, "City_Clean"]
        cities = sorted(
            (str(city) for city in city_source.dropna().unique() if str(city).strip()),
            key=str.casefold,
        )
        city = st.selectbox("City", options=[None, *cities], format_func=lambda value: "Any city" if value is None else value)
        strict_city = st.checkbox("Require an exact city match", value=False, disabled=city is None)
        strict_country = st.checkbox(
            "Require an exact country match", value=False, disabled=country_code is None
        )
        strict_services = st.checkbox("Require exact service matches", value=False)
        top_k = st.slider("Number of recommendations", min_value=1, max_value=25, value=10)

    with third:
        delivery_label = st.selectbox("Online delivery", options=list(TRI_STATE_PREFERENCES))
        booking_label = st.selectbox("Table booking", options=list(TRI_STATE_PREFERENCES))
        diverse_brands = st.checkbox("Prefer distinct restaurant brands", value=True)
        model_label = st.selectbox("Recommendation strategy", options=list(MODEL_LABELS))
        st.caption(f"Strategy: `{RANKING_STRATEGIES[MODEL_LABELS[model_label]]}`")

    budget_ready = max_cost_input <= 0 or bool(budget_currency)
    if not budget_ready:
        st.info("Choose a currency to use the maximum budget.")

    if st.button("Find restaurants", type="primary", key="find_restaurants", disabled=not budget_ready):
        payload = build_recommendation_payload(
            cuisines=cuisine_choices,
            price_tier=price_tier,
            max_cost=max_cost_input,
            budget_currency=budget_currency or None,
            city=city,
            country_code=country_code,
            online_delivery=TRI_STATE_PREFERENCES[delivery_label],
            table_booking=TRI_STATE_PREFERENCES[booking_label],
            strict_city=strict_city,
            strict_country=strict_country,
            strict_services=strict_services,
            allow_estimated_cost=allow_estimated_cost,
            diverse_brands=diverse_brands,
            model=MODEL_LABELS[model_label],
            top_k=top_k,
        )
        status_code, response = run_recommendation_query(system, payload)
        if status_code != 200:
            st.error(response["error"])
        elif not response["recommendations"]:
            st.warning(
                "No restaurants satisfy the selected constraints. Broaden the cuisine, price, "
                "city, country, or service filters and try again."
            )
            if response.get("meta"):
                st.caption(str(response["meta"]))
        else:
            results = pd.DataFrame(response["recommendations"])
            display_columns = [
                "Rank",
                "Restaurant Name",
                "Cuisines",
                "City",
                "Average Cost for two",
                "Currency",
                "Cost_Source",
                "Aggregate rating",
                "Match_Score",
            ]
            st.dataframe(results[display_columns], hide_index=True, use_container_width=True)
            st.caption(
                "Cost_Source labels observed prices versus imputed estimates. Match_Score is the "
                "selected strategy's ranking score; scores from different strategies are not "
                "directly comparable."
            )

    with st.expander("How ranking works and what the data can tell us"):
        st.markdown(
            "- Scikit-Learn uses the configured multi-criteria cosine ranking. Custom criterion "
            "weights apply to that engine; the neural and baseline strategies use their own "
            "fixed ranking methods.\n"
            "- Strict monetary budgets exclude rows with unknown original costs unless estimated "
            "prices are explicitly allowed.\n"
            "- The catalog contains restaurant attributes and aggregate ratings, not user clicks, "
            "bookings, orders, or satisfaction labels. Offline ranking metrics do not prove that "
            "real users will choose or like these recommendations."
        )
    st.caption("Local evaluation prototype. Public service deployment requires operational security controls.")


if __name__ == "__main__":
    main()
