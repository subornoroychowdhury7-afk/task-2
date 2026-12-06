"""Optional Streamlit UI backed by a verified, prebuilt recommender bundle."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

os.environ.setdefault("KERAS_BACKEND", "torch")

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from demo_app import handle_recommend_payload  # noqa: E402
from feedback_store import (
    FEEDBACK_VALUES,
    feedback_storage_mode,
    resolve_feedback_db_path,
    save_feedback,
)  # noqa: E402
from restaurant_recommender import (  # noqa: E402
    COUNTRY_CODE_MAP,
    RANKING_STRATEGIES,
    RestaurantRecommenderSystem,
    UserPreferences,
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


def _cuisine_tags(value: Any) -> set[str]:
    if isinstance(value, (list, tuple, set)):
        pieces = value
    elif isinstance(value, str):
        pieces = value.split(",")
    else:
        pieces = []
    return {str(item).strip().casefold() for item in pieces if str(item).strip()}


def _requested_cuisines(value: Any) -> list[str]:
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, (list, tuple, set)):
        values = list(value)
    else:
        values = []
    return [str(item).strip() for item in values if str(item).strip()]


def _display_price(row: Mapping[str, Any]) -> float | str:
    cost_source = str(row.get("Cost_Source") or "")
    cost_was_zero = row.get("Cost_Was_Zero") == 1
    value = row.get("Cost_Imputed") if cost_was_zero or cost_source == "Imputed Estimate" else row.get(
        "Average Cost for two"
    )
    if value is None or pd.isna(value):
        return "Estimate unavailable" if cost_was_zero or cost_source == "Imputed Estimate" else "Unavailable"
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return "Unavailable"
    if not numeric_value > 0:
        return "Estimate unavailable" if cost_was_zero or cost_source == "Imputed Estimate" else "Unavailable"
    return numeric_value


def _display_rating(row: Mapping[str, Any]) -> float | str:
    if str(row.get("Rating text") or "").strip().casefold() == "not rated":
        return "Not rated"
    value = row.get("Aggregate rating")
    if value is None or pd.isna(value):
        return "Not rated"
    try:
        rating = float(value)
    except (TypeError, ValueError):
        return "Not rated"
    return rating if rating > 0 else "Not rated"


def prepare_recommendation_table(recommendations: list[Mapping[str, Any]]) -> pd.DataFrame:
    """Build friendly UI labels while keeping raw API field names unchanged."""
    results = pd.DataFrame(recommendations)
    if results.empty:
        return pd.DataFrame(
            columns=[
                "Rank",
                "Restaurant Name",
                "Cuisines",
                "City",
                "Price for two",
                "Currency",
                "Price Data Source",
                "Rating",
                "Ranking Score",
            ]
        )
    results["Price for two"] = results.apply(_display_price, axis=1)
    results["Rating"] = results.apply(_display_rating, axis=1)
    results = results.rename(
        columns={
            "Cost_Source": "Price Data Source",
            "Match_Score": "Ranking Score",
        }
    )
    columns = [
        "Rank",
        "Restaurant Name",
        "Cuisines",
        "City",
        "Price for two",
        "Currency",
        "Price Data Source",
        "Rating",
        "Ranking Score",
    ]
    return results[columns]


def _preferences_from_payload(payload: Mapping[str, Any]) -> UserPreferences:
    """Reconstruct the validated scoring preferences used by the shared API path."""
    return UserPreferences(
        cuisines=payload.get("cuisines"),
        price_range=payload.get("price_range"),
        max_cost=payload.get("max_cost"),
        budget_currency=payload.get("budget_currency"),
        allow_estimated_cost=payload.get("allow_estimated_cost", False),
        city=payload.get("city"),
        country_code=payload.get("country_code"),
        online_delivery=payload.get("online_delivery"),
        table_booking=payload.get("table_booking"),
        min_rating=payload.get("min_rating", 0.0),
        strict_city=payload.get("strict_city", False),
        strict_country=payload.get("strict_country", False),
        strict_services=payload.get("strict_services", False),
        diverse_brands=payload.get("diverse_brands", True),
    )


def build_recommendation_explanations(
    row: Mapping[str, Any],
    payload: Mapping[str, Any],
    score_components: Mapping[str, float] | None = None,
) -> list[str]:
    """Separate exact score contributions from factual catalog matches."""
    explanations: list[str] = []
    score = row.get("Match_Score")
    if score_components:
        contributions = [
            f"{name}: {float(value):.6f}"
            for name, value in score_components.items()
            if abs(float(value)) >= 0.000001
        ]
        if contributions:
            explanations.append(
                "Score contributions (rounded to six decimals; total approximately Ranking Score "
                f"{float(score):.4f}): "
                + "; ".join(contributions)
                + "."
            )
        else:
            explanations.append(
                f"All score contributions are zero; Ranking Score is {float(score):.4f}."
            )

    catalog_matches: list[str] = []
    requested_cuisines = _requested_cuisines(payload.get("cuisines"))
    if requested_cuisines:
        available_cuisines = _cuisine_tags(row.get("Cuisines"))
        matched = [tag for tag in requested_cuisines if tag.casefold() in available_cuisines]
        if matched:
            catalog_matches.append(f"Cuisine tag(s) listed: {', '.join(matched)}")
        else:
            catalog_matches.append("no exact requested cuisine tag is listed")

    requested_tier = payload.get("price_range")
    if requested_tier is not None:
        actual_tier = row.get("Price range")
        tier_values = requested_tier if isinstance(requested_tier, (list, tuple, set)) else [requested_tier]
        try:
            tier_match = actual_tier is not None and int(actual_tier) in {int(item) for item in tier_values}
        except (TypeError, ValueError):
            tier_match = False
        if tier_match:
            catalog_matches.append(f"price tier {int(actual_tier)} matches the requested tier")
        else:
            catalog_matches.append(f"catalog price tier is {actual_tier}; requested {requested_tier}")

    requested_city = payload.get("city")
    if requested_city:
        actual_city = str(row.get("City") or "Unknown")
        if actual_city.casefold() == str(requested_city).casefold():
            catalog_matches.append(f"exact city match: {actual_city}")
        else:
            catalog_matches.append(f"catalog city is {actual_city}; requested {requested_city}")

    requested_country = payload.get("country_code")
    if requested_country is not None:
        expected_country = COUNTRY_CODE_MAP.get(int(requested_country), str(requested_country))
        actual_country = str(row.get("Country_Name") or "Unknown")
        if actual_country.casefold() == str(expected_country).casefold():
            catalog_matches.append(f"country match: {actual_country}")
        else:
            catalog_matches.append(f"catalog country is {actual_country}; requested {expected_country}")

    for field, label in (
        ("online_delivery", "Online delivery"),
        ("table_booking", "Table booking"),
    ):
        requested = payload.get(field)
        if requested is None:
            continue
        actual_text = str(row.get("Has Online delivery" if field == "online_delivery" else "Has Table booking") or "Unknown")
        normalized_value = actual_text.strip().casefold()
        actual = True if normalized_value == "yes" else False if normalized_value == "no" else None
        expected_text = "Yes" if requested else "No"
        match_text = "unknown" if actual is None else "match" if actual is requested else "does not match"
        catalog_matches.append(f"{label}: requested {expected_text}; catalog says {actual_text} ({match_text})")

    budget = payload.get("max_cost")
    currency = payload.get("budget_currency")
    if budget is not None and currency:
        cost = _display_price(row)
        cost_source = str(row.get("Cost_Source") or "Unknown")
        catalog_matches.append(
            f"budget eligibility: {cost} {row.get('Currency') or currency} for two "
            f"({cost_source}); maximum {budget} {currency}"
        )

    if catalog_matches:
        explanations.append("Catalog matches and filter facts: " + "; ".join(catalog_matches) + ".")

    if score is not None and not score_components:
        strategy = str(payload.get("model", "sklearn"))
        strategy_name = next((name for name, key in MODEL_LABELS.items() if key == strategy), strategy)
        explanations.append(f"Ranking score: {score} from {strategy_name}; scores are strategy-specific.")
    return explanations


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
    st.info("Prices are displayed in each restaurant's local currency and are not directly comparable.")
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
            key="country_code",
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
        model_label = st.selectbox(
            "Recommendation strategy", options=list(MODEL_LABELS), key="model_label"
        )
        st.caption(f"Strategy: `{RANKING_STRATEGIES[MODEL_LABELS[model_label]]}`")

    has_budget = max_cost_input > 0
    if not cuisine_choices and country_code is None and city is None and not has_budget:
        st.info(
            "Without a cuisine, location, or budget preference, results are a broad catalog "
            "ranking, not personalized recommendations. Any selected price tier or service "
            "filters still apply."
        )

    budget_ready = max_cost_input <= 0 or (bool(budget_currency) and country_code is not None)
    if max_cost_input > 0 and country_code is None:
        st.info("Choose a country to scope the budget; currency labels can be shared across countries.")
    elif max_cost_input > 0 and not budget_currency:
        st.info("Choose the source currency label used in the selected country.")
    simple_tfidf_ready = MODEL_LABELS[model_label] != "simple_tfidf" or bool(cuisine_choices)
    if not simple_tfidf_ready:
        st.warning(
            "Simple cuisine TF-IDF needs at least one selected cuisine. Without one, every "
            "restaurant receives zero cuisine similarity. Select a cuisine or choose another strategy."
        )

    if st.button(
        "Find restaurants",
        type="primary",
        key="find_restaurants",
        disabled=not budget_ready or not simple_tfidf_ready,
    ):
        st.session_state.pop("last_query", None)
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
            recommendations = response["recommendations"]
            prefs = _preferences_from_payload(payload)
            score_components = system.score_components_for_restaurants(
                prefs,
                payload["model"],
                [int(item["Restaurant ID"]) for item in recommendations],
            )
            for recommendation, components in zip(recommendations, score_components, strict=True):
                recommendation["_score_components"] = components
            st.session_state["last_query"] = {
                "query_id": str(uuid4()),
                "payload": payload,
                "recommendations": recommendations,
            }

    last_query = st.session_state.get("last_query")
    if last_query:
        st.dataframe(
            prepare_recommendation_table(last_query["recommendations"]),
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Price Data Source identifies observed prices versus estimates. Ranking Score is "
            "strategy-specific; scores from different strategies are not directly comparable."
        )

        with st.expander("Why these restaurants were recommended"):
            for recommendation in last_query["recommendations"]:
                st.text(f"Recommendation {recommendation['Rank']}: {recommendation['Restaurant Name']}")
                for explanation in build_recommendation_explanations(
                    recommendation,
                    last_query["payload"],
                    recommendation.get("_score_components"),
                ):
                    st.text(f"• {explanation}")

        st.subheader("Optional recommendation feedback")
        st.caption(
            "Feedback is linked to this query and restaurant, with no name, email, or account ID. "
            "It is currently audit-only and does not change rankings or train models. "
            f"Storage mode: {feedback_storage_mode()}. For durable hosted storage, install "
            "requirements-postgres.txt and configure RESTAURANT_RECOMMENDER_DATABASE_URL "
            "with a managed PostgreSQL connection string stored in the host secret manager."
        )
        st.code(f"Query ID: {last_query['query_id']}", language="text")
        recommendation_options = list(range(len(last_query["recommendations"])))
        with st.form("recommendation_feedback_form", clear_on_submit=False):
            selected_index = st.selectbox(
                "Restaurant",
                options=recommendation_options,
                format_func=lambda index: (
                    f"#{last_query['recommendations'][index]['Rank']} — "
                    f"{last_query['recommendations'][index]['Restaurant Name']}"
                ),
                key="feedback_restaurant_index",
            )
            selected_feedback = st.selectbox("Your feedback", options=FEEDBACK_VALUES)
            feedback_submitted = st.form_submit_button("Save feedback")
        if feedback_submitted:
            selected = last_query["recommendations"][selected_index]
            try:
                save_feedback(
                    resolve_feedback_db_path(),
                    query_id=last_query["query_id"],
                    restaurant_id=selected["Restaurant ID"],
                    model_strategy=last_query["payload"]["model"],
                    rank=selected["Rank"],
                    feedback=selected_feedback,
                )
            except Exception as exc:  # database drivers expose different exception classes
                st.error(f"Feedback could not be saved ({type(exc).__name__}).")
            else:
                st.success("Feedback saved. It will not change this recommendation ranking.")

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
