"""Prepare blinded participant packets for a small real-world recommender study.

The script uses a trusted, prebuilt artifact bundle and emits A/B-labelled top-five
lists. The strategy mapping is written to a separate facilitator-only key file.
No participant responses are generated. Keep the output directory private.
"""

from __future__ import annotations

import argparse
import json
import secrets
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from restaurant_recommender import RestaurantRecommenderSystem, UserPreferences

STRATEGY_PAIRS = (
    ("popularity", "simple_tfidf"),
    ("simple_tfidf", "sklearn"),
    ("sklearn", "pytorch"),
    ("pytorch", "keras"),
    ("keras", "popularity"),
)


def build_study_scenarios() -> list[dict[str, Any]]:
    """Five realistic scenarios with explicit preference criteria."""
    return [
        {
            "task_id": "S1",
            "title": "Italian and pizza delivery in New Delhi",
            "prompt": "You want an affordable Italian or pizza meal in New Delhi and need online delivery.",
            "criteria": "Cuisine: Italian, Pizza; price tier: 2; city: New Delhi; online delivery required.",
            "preferences": UserPreferences(
                cuisines=["Italian", "Pizza"],
                price_range=2,
                city="New Delhi",
                country_code=1,
                online_delivery=True,
                strict_city=True,
                strict_country=True,
                strict_services=True,
            ),
        },
        {
            "task_id": "S2",
            "title": "Upscale Japanese dining with table booking",
            "prompt": "You are looking for an upscale Japanese or sushi restaurant and want to reserve a table.",
            "criteria": "Cuisine: Japanese, Sushi; price tier: 4; table booking required.",
            "preferences": UserPreferences(
                cuisines=["Japanese", "Sushi"],
                price_range=4,
                table_booking=True,
                strict_services=True,
            ),
        },
        {
            "task_id": "S3",
            "title": "Cafe, bakery and desserts in Gurgaon",
            "prompt": "You want a casual cafe, bakery or dessert place in Gurgaon.",
            "criteria": "Cuisine: Cafe, Bakery, Desserts; price tier: 2; city: Gurgaon.",
            "preferences": UserPreferences(
                cuisines=["Cafe", "Bakery", "Desserts"],
                price_range=2,
                city="Gurgaon",
                country_code=1,
                strict_city=True,
                strict_country=True,
            ),
        },
        {
            "task_id": "S4",
            "title": "North Indian family dinner in New Delhi",
            "prompt": "You are planning a family dinner and prefer North Indian or Mughlai food with table booking.",
            "criteria": "Cuisine: North Indian, Mughlai; price tier: 3; city: New Delhi; table booking required.",
            "preferences": UserPreferences(
                cuisines=["North Indian", "Mughlai"],
                price_range=3,
                city="New Delhi",
                country_code=1,
                table_booking=True,
                strict_city=True,
                strict_country=True,
                strict_services=True,
            ),
        },
        {
            "task_id": "S5",
            "title": "Mixed-cuisine dinner in London",
            "prompt": "You want an Indian, British or Italian restaurant in London for an upper mid-range dinner.",
            "criteria": "Cuisine: Indian, British, Italian; price tier: 3; city: London.",
            "preferences": UserPreferences(
                cuisines=["Indian", "British", "Italian"],
                price_range=3,
                city="London",
                country_code=215,
                strict_city=True,
                strict_country=True,
            ),
        },
    ]


def _participant_codes(count: int) -> list[str]:
    codes: set[str] = set()
    while len(codes) < count:
        codes.add("P" + secrets.token_hex(3).upper())
    return sorted(codes)


def _packet_row(
    participant_code: str,
    scenario: dict[str, Any],
    query_id: str,
    blind_label: str,
    row: pd.Series,
    rank: int,
    shared: bool,
) -> dict[str, Any]:
    price_is_estimate = str(row.get("Cost_Source", "Observed")) == "Imputed Estimate"
    price = row.get("Cost_Imputed") if price_is_estimate else row.get("Average Cost for two")
    if pd.isna(price):
        price = ""
    return {
        "participant_code": participant_code,
        "consent_confirmed": "",
        "study_date": "",
        "task_id": scenario["task_id"],
        "query_id": query_id,
        "scenario_title": scenario["title"],
        "scenario_prompt": scenario["prompt"],
        "preference_criteria": scenario["criteria"],
        "blind_list_label": blind_label,
        "restaurant_rank": rank,
        "restaurant_id": int(row["Restaurant ID"]),
        "restaurant_name": str(row["Restaurant Name"]),
        "city": str(row["City"]),
        "country": str(row["Country_Name"]),
        "cuisines": str(row["Cuisines"]),
        "price_range": int(row["Price range"]),
        "price_for_two_local_currency": price,
        "currency": str(row["Currency"]),
        "price_is_estimate": bool(price_is_estimate),
        "has_table_booking": str(row["Has Table booking"]),
        "has_online_delivery": str(row["Has Online delivery"]),
        "shared_across_lists": bool(shared),
        "relevance_rating_1_to_5": "",
        "list_preference_A_B_tie": "",
    }


def prepare_study(
    artifacts_dir: str | Path,
    output_dir: str | Path,
    participants: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    if participants < 5:
        raise ValueError("Use at least five participant packets for the planned pilot.")
    if participants > 100:
        raise ValueError("participants must be <= 100 to keep the study manageable.")

    output = Path(output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite non-empty study directory: {output}. "
            "Choose a new private output directory."
        )
    output.mkdir(parents=True, exist_ok=True)
    participant_dir = output / "participants"
    participant_dir.mkdir(parents=True, exist_ok=True)

    system = RestaurantRecommenderSystem.load(artifacts_dir)
    scenarios = build_study_scenarios()
    rng = np.random.default_rng(seed)
    codes = _participant_codes(participants)

    # Reuse deterministic top-five results for the same (scenario, strategy) pair.
    recommendation_cache: dict[tuple[str, str], pd.DataFrame] = {}
    for scenario in scenarios:
        for strategy in sorted({engine for pair in STRATEGY_PAIRS for engine in pair}):
            recs = system.recommend(scenario["preferences"], top_k=5, model=strategy)
            if len(recs) != 5:
                raise ValueError(
                    f"Scenario {scenario['task_id']} returned {len(recs)} rows for {strategy}; "
                    "each study list must contain exactly five recommendations. Adjust the scenario "
                    "or filters and rerun in a new output directory."
                )
            recommendation_cache[(scenario["task_id"], strategy)] = recs.copy()

    study_key_rows: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []

    for participant_index, participant_code in enumerate(codes):
        packet_rows: list[dict[str, Any]] = []
        scenario_order = rng.permutation(len(scenarios)).tolist()
        for scenario_index in scenario_order:
            scenario = scenarios[scenario_index]
            # A five-edge cycle makes every engine appear twice per participant.
            # Across five participants, each pair is assigned to every scenario once.
            strategy_1, strategy_2 = STRATEGY_PAIRS[(participant_index + scenario_index) % len(STRATEGY_PAIRS)]
            if int(rng.integers(0, 2)) == 0:
                strategy_a, strategy_b = strategy_1, strategy_2
            else:
                strategy_a, strategy_b = strategy_2, strategy_1

            query_id = f"{participant_code}-{scenario['task_id']}"
            rec_a = recommendation_cache[(scenario["task_id"], strategy_a)]
            rec_b = recommendation_cache[(scenario["task_id"], strategy_b)]
            ids_a = set(rec_a["Restaurant ID"].astype(int))
            ids_b = set(rec_b["Restaurant ID"].astype(int))
            shared_ids = ids_a & ids_b

            for label, recommendations in (("A", rec_a), ("B", rec_b)):
                for rank, (_, row) in enumerate(recommendations.iterrows(), start=1):
                    packet_rows.append(
                        _packet_row(
                            participant_code=participant_code,
                            scenario=scenario,
                            query_id=query_id,
                            blind_label=label,
                            row=row,
                            rank=rank,
                            shared=int(row["Restaurant ID"]) in shared_ids,
                        )
                    )

            study_key_rows.append(
                {
                    "participant_code": participant_code,
                    "task_id": scenario["task_id"],
                    "query_id": query_id,
                    "strategy_pair": f"{strategy_a}|{strategy_b}",
                }
            )
            manifest_rows.append(
                {
                    "participant_code": participant_code,
                    "task_id": scenario["task_id"],
                    "query_id": query_id,
                    "shared_restaurant_count": len(shared_ids),
                }
            )

        packet = pd.DataFrame(packet_rows)
        packet.to_csv(participant_dir / f"{participant_code}_packet.csv", index=False)

    pd.DataFrame(study_key_rows).to_csv(output / "study_key.csv", index=False)
    pd.DataFrame(manifest_rows).to_csv(output / "facilitator_manifest.csv", index=False)

    instructions = [
        "# Facilitator instructions — private study materials",
        "",
        "1. Keep this directory private. Never share study_key.csv or facilitator_manifest.csv with participants.",
        "2. Give each volunteer only their matching file under participants/ and the participant instructions.",
        "3. Obtain explicit informed consent before recording any ratings. Record the same consent value on every row for that participant: true only after explicit agreement; false or blank otherwise.",
        "4. Ask participants to rate every restaurant from 1 (not relevant) to 5 (highly relevant).",
        "5. Ask which complete list is more useful overall: A, B, or tie. Enter this value once per query/comparison only.",
        "6. If shared_across_lists is true, the same restaurant appears in both lists; enter the same relevance rating in both rows.",
        "7. Ask volunteers to enter a study date in YYYY-MM-DD format. Do not collect names, email addresses, phone numbers, or other identifying details.",
        "8. After collection, combine the completed packets into one response CSV. Keep the response CSV and this directory private.",
        "9. Analyze using scripts/analyze_human_evaluation.py with --study-key pointing to this directory's study_key.csv.",
        "",
        "The packets contain randomized A/B labels and omit model names. The five strategy pairs are rotated across scenarios and participants. The five-person design is a pilot only.",
    ]
    (output / "FACILITATOR_INSTRUCTIONS.md").write_text("\n".join(instructions) + "\n", encoding="utf-8")
    (output / "PARTICIPANT_INSTRUCTIONS.md").write_text(
        "# Restaurant recommendation study\n\n"
        "You will see five restaurant-search scenarios. For each scenario, compare list A with list B. "
        "The recommendation systems are intentionally anonymous.\n\n"
        "## Consent statement\n\n"
        "Please read before responding: I confirm that I am an adult (18 or older), that participation is voluntary, "
        "and that I may stop at any time. I understand that my anonymous study code and restaurant relevance ratings "
        "will be used to evaluate this recommendation prototype for a machine-learning internship project and may be "
        "summarized in an aggregate report. The response file does not ask for my name or contact details. I agree to "
        "participate by recording true in consent_confirmed on every row of my packet. If I do not agree, I will leave "
        "the field blank or record false on every row.\n\n"
        "- Rate every restaurant from 1 (not relevant to this request) to 5 (highly relevant).\n"
        "- Choose which complete list is more useful overall: A, B, or tie. Enter the list preference only once for that scenario.\n"
        "- If the same restaurant appears in both lists, it is marked shared_across_lists; give it the same rating in both rows.\n"
        "- Prices are shown in the restaurant's local currency. Estimated prices are explicitly marked.\n"
        "- Participation is voluntary. Do not enter your name, contact details, or other identifying information in the response file.\n"
        "- Record the same consent_confirmed value on every row in your packet. Use true only after reading the study explanation and explicitly agreeing to participate; otherwise leave it blank.\n"
        "- Record the study date in YYYY-MM-DD format.\n\n"
        "The study is a small pilot. There are no right or wrong ratings; please use your own judgment.\n",
        encoding="utf-8",
    )
    summary = {
        "participant_packet_count": participants,
        "scenario_count": len(scenarios),
        "comparisons_per_participant": len(scenarios),
        "top_k": 5,
        "strategy_pairs": [list(pair) for pair in STRATEGY_PAIRS],
        "dataset_sha256": system.dataset_sha256,
        "artifact_schema": "2.2",
        "randomization_seed": seed,
        "human_responses_generated": False,
        "warning": "No participant data or human ratings are generated by this script.",
    }
    (output / "study_manifest.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--output-dir", type=Path, default=Path("private/human_evaluation_study"))
    parser.add_argument("--participants", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = prepare_study(
        artifacts_dir=args.artifacts,
        output_dir=args.output_dir,
        participants=args.participants,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("Packets prepared. Recruit real volunteers and collect consented ratings; no responses were fabricated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
