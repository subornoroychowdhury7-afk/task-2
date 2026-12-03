"""Lightweight REST API & Interactive Web Demo UI (stdlib HTTP server).

Run:
    python demo_app.py --port 8000
Optional pre-saved artifacts:
    python restaurant_recommender.py --epochs 20 --save-dir artifacts
    python demo_app.py --artifacts artifacts --port 8000
"""

from __future__ import annotations

import argparse
import html
import json
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from restaurant_recommender import (
    CURRENCY_ALIASES,
    RestaurantRecommenderSystem,
    UserPreferences,
)

logger = logging.getLogger(__name__)

_SUPPORTED_CURRENCIES = sorted(set(CURRENCY_ALIASES.values()))


def build_demo_html(cities: list[str]) -> str:
    """Render standalone single-page HTML recommendation interface."""
    city_options = "\n".join(
        f'<option value="{html.escape(c)}">{html.escape(c)}</option>' for c in cities
    )
    currency_options = "\n".join(
        f'<option value="{html.escape(c)}">{html.escape(c)}</option>'
        for c in _SUPPORTED_CURRENCIES
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Task 2 — Content-Based Restaurant Recommender</title>
<style>
  body {{ font-family: system-ui, -apple-system, Segoe UI, sans-serif; background: #f8fafc; color: #0f172a; margin: 0; padding: 24px; }}
  .container {{ max-width: 1080px; margin: 0 auto; }}
  .card {{ background: #ffffff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 20px; margin-bottom: 20px; box-shadow: 0 1px 3px rgba(15,23,42,0.06); }}
  h1 {{ margin-top: 0; color: #0f172a; font-size: 1.55rem; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; }}
  label {{ display: block; font-size: 0.82rem; font-weight: 600; color: #334155; margin-bottom: 4px; }}
  input, select {{ width: 100%; box-sizing: border-box; padding: 8px 10px; border: 1px solid #cbd5e1; border-radius: 6px; font-size: 0.92rem; }}
  .checks {{ display: flex; flex-wrap: wrap; gap: 16px; margin-top: 12px; align-items: center; }}
  .checks label {{ display: inline-flex; gap: 6px; align-items: center; font-weight: 500; margin: 0; }}
  .checks input {{ width: auto; }}
  button {{ background: #2563eb; color: white; border: none; padding: 10px 18px; border-radius: 7px; font-weight: 600; cursor: pointer; margin-top: 14px; }}
  button:hover {{ background: #1d4ed8; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 0.88rem; }}
  th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid #e2e8f0; }}
  th {{ background: #0f172a; color: white; font-weight: 600; }}
  .meta {{ padding: 10px 14px; border-radius: 7px; background: #eff6ff; border: 1px solid #bfdbfe; color: #1e3a8a; font-size: 0.9rem; }}
  .err {{ padding: 10px 14px; border-radius: 7px; background: #fef2f2; border: 1px solid #fecaca; color: #991b1b; font-size: 0.9rem; }}
</style>
</head>
<body>
<div class="container">
  <div class="card">
    <h1>Restaurant Recommendation System (Task 2 Prototype)</h1>
    <p style="color:#475569;margin-bottom:14px;">Search restaurants across 5 engines with strict constraint protection and explicit currency-scoped budgeting.</p>
    <div class="grid">
      <div>
        <label>Cuisines (comma-separated)</label>
        <input id="cuisines" value="Italian, Pizza" placeholder="e.g. Italian, Sushi" />
      </div>
      <div>
        <label>Engine</label>
        <select id="model">
          <option value="sklearn" selected>Scikit-Learn Weighted Cosine</option>
          <option value="pytorch">PyTorch 32-D Autoencoder</option>
          <option value="keras">Keras Multi-Task Network</option>
          <option value="simple_tfidf">Simple Cuisine TF-IDF Baseline</option>
          <option value="popularity">Popularity Baseline</option>
        </select>
      </div>
      <div>
        <label>Price Tier (1–4, optional)</label>
        <select id="price_range">
          <option value="">Any</option>
          <option value="1">1 — Budget</option>
          <option value="2" selected>2 — Mid-Range</option>
          <option value="3">3 — Upper Mid</option>
          <option value="4">4 — Luxury</option>
        </select>
      </div>
      <div>
        <label>City</label>
        <input id="city" list="city-list" value="New Delhi" placeholder="Optional city" />
        <datalist id="city-list">{city_options}</datalist>
      </div>
      <div>
        <label>Max Cost for Two (optional)</label>
        <input id="max_cost" type="number" min="1" placeholder="e.g. 1200" />
      </div>
      <div>
        <label>Budget Currency (required w/ Max Cost)</label>
        <select id="budget_currency">
          <option value="">-- Select Currency --</option>
          {currency_options}
        </select>
      </div>
    </div>
    <div class="checks">
      <label><input type="checkbox" id="online_delivery" checked /> Online Delivery</label>
      <label><input type="checkbox" id="table_booking" /> Table Booking</label>
      <label><input type="checkbox" id="strict_city" checked /> Strict City Filter</label>
      <label><input type="checkbox" id="strict_services" /> Strict Service Filter</label>
      <label><input type="checkbox" id="diverse_brands" checked /> Deduplicate Chain Brands</label>
    </div>
    <button onclick="runSearch()">Recommend Restaurants</button>
  </div>
  <div class="card">
    <div id="status" class="meta">Ready. Adjust preferences above and click Recommend Restaurants.</div>
    <div id="results"></div>
  </div>
</div>
<script>
async function runSearch() {{
  const payload = {{
    cuisines: document.getElementById("cuisines").value || null,
    model: document.getElementById("model").value,
    price_range: document.getElementById("price_range").value ? parseInt(document.getElementById("price_range").value) : null,
    city: document.getElementById("city").value || null,
    max_cost: document.getElementById("max_cost").value ? parseFloat(document.getElementById("max_cost").value) : null,
    budget_currency: document.getElementById("budget_currency").value || null,
    online_delivery: document.getElementById("online_delivery").checked ? true : null,
    table_booking: document.getElementById("table_booking").checked ? true : null,
    strict_city: document.getElementById("strict_city").checked,
    strict_services: document.getElementById("strict_services").checked,
    diverse_brands: document.getElementById("diverse_brands").checked,
    top_k: 10
  }};
  const statusEl = document.getElementById("status");
  const resEl = document.getElementById("results");
  statusEl.className = "meta";
  statusEl.textContent = "Scoring catalog...";
  const resp = await fetch("/api/recommend", {{
    method: "POST",
    headers: {{"Content-Type": "application/json"}},
    body: JSON.stringify(payload)
  }});
  const data = await resp.json();
  if (!resp.ok) {{
    statusEl.className = "err";
    statusEl.textContent = data.error || "Invalid request.";
    resEl.innerHTML = "";
    return;
  }}
  statusEl.className = "meta";
  statusEl.textContent = data.meta.message;
  if (!data.recommendations.length) {{
    resEl.innerHTML = "<p>No restaurants matched strict constraints.</p>";
    return;
  }}
  const rows = data.recommendations.map(r => `
    <tr>
      <td>#${{r.Rank}}</td>
      <td><b>${{r["Restaurant Name"]}}</b></td>
      <td>${{r.City}}</td>
      <td>${{r.Cuisines}}</td>
      <td>Tier ${{r["Price range"]}}</td>
      <td>${{r["Average Cost for two"]}} ${{r.Currency}}</td>
      <td>${{r["Aggregate rating"].toFixed(1)}} (${{r.Votes}})</td>
      <td>${{r.Match_Score.toFixed(4)}}</td>
    </tr>`).join("");
  resEl.innerHTML = `<table><thead><tr><th>Rank</th><th>Restaurant</th><th>City</th><th>Cuisines</th><th>Tier</th><th>Cost for 2</th><th>Rating</th><th>Score</th></tr></thead><tbody>${{rows}}</tbody></table>`;
}}
</script>
</body>
</html>"""


def handle_recommend_payload(
    system: RestaurantRecommenderSystem,
    payload: dict[str, Any],
) -> tuple[int, dict[str, Any]]:
    """Pure request handler enabling deterministic unit testing without network sockets."""
    try:
        prefs = UserPreferences(
            cuisines=payload.get("cuisines"),
            price_range=payload.get("price_range"),
            max_cost=payload.get("max_cost"),
            budget_currency=payload.get("budget_currency"),
            city=payload.get("city"),
            country_code=payload.get("country_code"),
            online_delivery=payload.get("online_delivery"),
            table_booking=payload.get("table_booking"),
            min_rating=float(payload.get("min_rating", 0.0)),
            strict_city=bool(payload.get("strict_city", False)),
            strict_services=bool(payload.get("strict_services", False)),
            diverse_brands=bool(payload.get("diverse_brands", True)),
        )
        top_k = int(payload.get("top_k", 10))
        model = str(payload.get("model", "sklearn"))
        relax = bool(payload.get("relax_on_empty", False))
        df_recs = system.recommend(prefs, top_k=top_k, model=model, relax_on_empty=relax)
        return 200, {
            "meta": dict(system.last_query_meta_),
            "recommendations": df_recs.to_dict(orient="records"),
        }
    except (ValueError, TypeError) as exc:
        return 400, {"error": str(exc)}


def make_handler(system: RestaurantRecommenderSystem):
    assert system.df is not None
    cities = sorted(system.df["City_Clean"].unique().tolist())
    page_html = build_demo_html(cities).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/api/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "restaurants": int(len(system.df)),
                        "keras_backend": system.neural_artifacts.get("keras_backend"),
                    },
                )
            elif self.path == "/" or self.path.startswith("/?"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page_html)))
                self.end_headers()
                self.wfile.write(page_html)
            else:
                self._send_json(404, {"error": f"Unknown route: {self.path}"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(body.decode("utf-8"))
            except json.JSONDecodeError as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                return

            if self.path == "/api/recommend":
                code, resp = handle_recommend_payload(system, payload)
                self._send_json(code, resp)
            elif self.path == "/api/similar":
                try:
                    seed, sim_df = system.recommend_similar(
                        restaurant_query=payload["restaurant_query"],
                        top_k=int(payload.get("top_k", 5)),
                        model=str(payload.get("model", "sklearn")),
                        city=payload.get("city"),
                        same_city=bool(payload.get("same_city", False)),
                    )
                    self._send_json(
                        200,
                        {
                            "seed": {
                                "Restaurant ID": int(seed["Restaurant ID"]),
                                "Restaurant Name": str(seed["Restaurant Name"]),
                                "City": str(seed["City_Clean"]),
                            },
                            "similar": sim_df.to_dict(orient="records"),
                        },
                    )
                except (KeyError, ValueError, TypeError) as exc:
                    self._send_json(400, {"error": str(exc)})
            else:
                self._send_json(404, {"error": f"Unknown route: {self.path}"})

        def log_message(self, format: str, *args: Any) -> None:
            logger.info(format, *args)

    return Handler


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Task 2 Restaurant Recommender Web Demo & API")
    parser.add_argument("--artifacts", type=str, default=None, help="Load serialized artifact directory")
    parser.add_argument("--epochs", type=int, default=15, help="Epochs if fitting from scratch")
    parser.add_argument("--port", type=int, default=8000, help="HTTP server port")
    args = parser.parse_args()

    art_path = Path(args.artifacts) if args.artifacts else None
    if art_path and (art_path / "metadata.json").exists():
        rec = RestaurantRecommenderSystem.load(art_path)
    else:
        rec = RestaurantRecommenderSystem(random_state=42).fit(epochs=args.epochs)

    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(rec))
    print(f"Serving Task 2 Demo UI & API on http://127.0.0.1:{args.port}")
    server.serve_forever()
