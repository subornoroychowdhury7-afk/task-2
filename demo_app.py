"""Lightweight, Security-Hardened REST API & Interactive Web Demo UI.

Run:
    python demo_app.py --port 8000
Optional pre-saved verified artifacts:
    python restaurant_recommender.py --epochs 20 --save-dir artifacts
    python demo_app.py --artifacts artifacts --port 8000
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from api_protection import ApiProtector, is_loopback_host
from restaurant_recommender import (
    COUNTRY_CODE_MAP,
    CURRENCY_ALIASES,
    DEFAULT_CRITERION_WEIGHTS,
    RestaurantRecommenderSystem,
    UserPreferences,
)

logger = logging.getLogger(__name__)

MAX_REQUEST_BYTES = 64 * 1024  # 64 KB cap per POST JSON body
_SUPPORTED_CURRENCIES = sorted(set(CURRENCY_ALIASES.values()))

API_SCHEMA_DOCS: dict[str, Any] = {
    "service": "Task 2 Restaurant Recommendation API",
    "max_request_bytes": MAX_REQUEST_BYTES,
    "endpoints": {
        "GET /api/health": {
            "description": "Service readiness, catalog size, and active Keras backend.",
            "responses": {"200": {"status": "ok", "restaurants": "int", "keras_backend": "str"}},
        },
        "GET /api/docs": {
            "description": "Machine-readable API contract and error schema.",
        },
        "POST /api/recommend": {
            "content_type": "application/json",
            "request_object_fields": {
                "cuisines": "str | list[str] | null",
                "model": "popularity | simple_tfidf | sklearn | pytorch | keras (default: sklearn)",
                "price_range": "int (1..4) | list[int] | null",
                "max_cost": "float > 0 | null (requires country_code; budget_currency is optional)",
                "budget_currency": "str | null (e.g. INR, GBP, USD)",
                "allow_estimated_cost": "strict JSON boolean (default: false)",
                "city": "non-empty str | null; an ambiguous city requires country_code",
                "country_code": f"supported dataset country code {sorted(COUNTRY_CODE_MAP)} | null",
                "online_delivery": "strict JSON boolean | null",
                "table_booking": "strict JSON boolean | null",
                "min_rating": "float in [0.0, 5.0] (default: 0.0)",
                "strict_city": "strict JSON boolean (default: false; true requires city)",
                "strict_country": "strict JSON boolean (default: false; true requires country_code)",
                "strict_services": "strict JSON boolean (default: false)",
                "diverse_brands": "strict JSON boolean (default: true)",
                "relax_on_empty": "strict JSON boolean (default: false)",
                "top_k": "int >= 1 (default: 10)",
                "weights": "dict[str, float] | null (applies strictly to model='sklearn')",
            },
            "responses": {
                "200": {"meta": "dict", "recommendations": "list[dict]"},
                "400": "Malformed JSON, invalid field types, string booleans, or validation error",
                "401": "Missing or invalid bearer token when API_TOKEN is configured",
                "413": f"Request Content-Length exceeds {MAX_REQUEST_BYTES} bytes",
                "415": "Unsupported Content-Type (expected application/json)",
                "429": "Per-process rate limit exceeded",
            },
        },
        "POST /api/similar": {
            "content_type": "application/json",
            "request_object_fields": {
                "restaurant_query": "int (Restaurant ID) | str (required)",
                "city": "str | null",
                "model": "sklearn | pytorch | keras (default: sklearn)",
                "same_city": "strict JSON boolean (default: false)",
                "strict_unique": "strict JSON boolean (default: false)",
                "top_k": "int >= 1 (default: 5)",
            },
            "response_fields": {
                "Content_Similarity": "raw cosine similarity between the seed and candidate",
                "Final_Ranking_Score": "0.88 * cosine similarity + 0.12 * Quality_Score; score used to rank results",
                "Similarity": "backward-compatible alias of Content_Similarity",
            },
        },
    },
}


_MISSING = object()


def _parse_strict_bool(value: Any, field_name: str, default: bool) -> bool:
    """Require actual JSON booleans; omitted fields use defaults, explicit null is invalid."""
    if value is _MISSING:
        return default
    if isinstance(value, bool):
        return value
    raise ValueError(
        f"Field '{field_name}' must be a JSON boolean (true or false), "
        f"got {type(value).__name__}: {value!r}."
    )


def _parse_optional_strict_bool(value: Any, field_name: str) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    raise ValueError(
        f"Field '{field_name}' must be a JSON boolean (true or false) or null, "
        f"got {type(value).__name__}: {value!r}."
    )


def _parse_strict_int(value: Any, field_name: str, default: int | None = None) -> int | None:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"Field '{field_name}' must be an integer, got {type(value).__name__}: {value!r}."
        )
    return int(value)


def _parse_optional_float(value: Any, field_name: str, default: float | None = None) -> float | None:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"Field '{field_name}' must be a number, got {type(value).__name__}: {value!r}."
        )
    return float(value)


def build_demo_html(cities: list[str]) -> str:
    """Render standalone single-page HTML interface using XSS-safe DOM rendering."""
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
  .container {{ max-width: 1120px; margin: 0 auto; }}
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
  table {{ width: 100%; border-collapse: collapse; margin-top: 12px; font-size: 0.87rem; }}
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
    <p style="color:#475569;margin-bottom:14px;">Search restaurants across 5 engines with strict currency-scoped budgets and unknown-cost exclusion by default.</p>
    <div class="grid">
      <div>
        <label>Cuisines (comma-separated)</label>
        <input id="cuisines" value="Italian, Pizza" placeholder="e.g. Italian, Sushi" />
      </div>
      <div>
        <label>Engine</label>
        <select id="model">
          <option value="sklearn" selected>Scikit-Learn Weighted Cosine (custom weights)</option>
          <option value="pytorch">PyTorch 32-D Autoencoder</option>
          <option value="keras">Keras Multi-Task Network</option>
          <option value="simple_tfidf">Simple Cuisine TF-IDF Baseline</option>
          <option value="popularity">Bayesian Quality/Popularity Baseline</option>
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
        <label>Country Code (required for budget; see dataset codes)</label>
        <input id="country_code" type="number" step="1" min="1" placeholder="e.g. 1 for India" />
      </div>
      <div>
        <label>Max Cost for Two (optional)</label>
        <input id="max_cost" type="number" min="1" placeholder="e.g. 1200" />
      </div>
      <div>
        <label>Budget Currency (optional; must match Country Code)</label>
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
      <label><input type="checkbox" id="allow_estimated_cost" /> Allow Estimated Costs</label>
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
function makeCell(text, bold) {{
  const td = document.createElement("td");
  if (bold) {{
    const strong = document.createElement("strong");
    strong.textContent = text;
    td.appendChild(strong);
  }} else {{
    td.textContent = text;
  }}
  return td;
}}

async function runSearch() {{
  const payload = {{
    cuisines: document.getElementById("cuisines").value || null,
    model: document.getElementById("model").value,
    price_range: document.getElementById("price_range").value ? parseInt(document.getElementById("price_range").value, 10) : null,
    city: document.getElementById("city").value || null,
    country_code: document.getElementById("country_code").value ? parseInt(document.getElementById("country_code").value, 10) : null,
    max_cost: document.getElementById("max_cost").value ? parseFloat(document.getElementById("max_cost").value) : null,
    budget_currency: document.getElementById("budget_currency").value || null,
    allow_estimated_cost: document.getElementById("allow_estimated_cost").checked,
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
    resEl.replaceChildren();
    return;
  }}
  statusEl.className = "meta";
  statusEl.textContent = data.meta.message;
  if (!data.recommendations.length) {{
    const emptyP = document.createElement("p");
    emptyP.textContent = "No restaurants matched strict constraints.";
    resEl.replaceChildren(emptyP);
    return;
  }}
  const table = document.createElement("table");
  const thead = document.createElement("thead");
  const hdrRow = document.createElement("tr");
  ["Rank", "Restaurant", "City", "Cuisines", "Tier", "Cost for 2", "Rating", "Score"].forEach(col => {{
    const th = document.createElement("th");
    th.textContent = col;
    hdrRow.appendChild(th);
  }});
  thead.appendChild(hdrRow);
  const tbody = document.createElement("tbody");
  data.recommendations.forEach(r => {{
    const tr = document.createElement("tr");
    const costLabel = r.Cost_Was_Zero === 1
      ? `~${{r.Cost_Imputed}} ${{r.Currency}} (Estimated)`
      : `${{r["Average Cost for two"]}} ${{r.Currency}}`;
    tr.appendChild(makeCell("#" + String(r.Rank), false));
    tr.appendChild(makeCell(String(r["Restaurant Name"]), true));
    tr.appendChild(makeCell(String(r.City), false));
    tr.appendChild(makeCell(String(r.Cuisines), false));
    tr.appendChild(makeCell("Tier " + String(r["Price range"]), false));
    tr.appendChild(makeCell(costLabel, false));
    tr.appendChild(makeCell(`${{Number(r["Aggregate rating"]).toFixed(1)}} (${{r.Votes}})`, false));
    tr.appendChild(makeCell(Number(r.Match_Score).toFixed(4), false));
    tbody.appendChild(tr);
  }});
  table.appendChild(thead);
  table.appendChild(tbody);
  resEl.replaceChildren(table);
}}
</script>
</body>
</html>"""


def handle_recommend_payload(
    system: RestaurantRecommenderSystem,
    payload: Any,
) -> tuple[int, dict[str, Any]]:
    """Pure validated request handler enabling unit testing without sockets."""
    if not isinstance(payload, dict):
        return 400, {"error": "Request JSON body must be a JSON object."}
    try:
        weights_raw = payload.get("weights")
        weights = dict(DEFAULT_CRITERION_WEIGHTS) if weights_raw is None else weights_raw
        prefs = UserPreferences(
            cuisines=payload.get("cuisines"),
            price_range=payload.get("price_range"),
            max_cost=_parse_optional_float(payload.get("max_cost"), "max_cost"),
            budget_currency=payload.get("budget_currency"),
            allow_estimated_cost=_parse_strict_bool(payload.get("allow_estimated_cost", _MISSING), "allow_estimated_cost", False),
            city=payload.get("city"),
            country_code=_parse_strict_int(payload.get("country_code"), "country_code"),
            online_delivery=_parse_optional_strict_bool(payload.get("online_delivery"), "online_delivery"),
            table_booking=_parse_optional_strict_bool(payload.get("table_booking"), "table_booking"),
            min_rating=_parse_optional_float(payload.get("min_rating"), "min_rating", 0.0) or 0.0,
            strict_city=_parse_strict_bool(payload.get("strict_city", _MISSING), "strict_city", False),
            strict_country=_parse_strict_bool(payload.get("strict_country", _MISSING), "strict_country", False),
            strict_services=_parse_strict_bool(payload.get("strict_services", _MISSING), "strict_services", False),
            diverse_brands=_parse_strict_bool(payload.get("diverse_brands", _MISSING), "diverse_brands", True),
            weights=weights,
        )
        top_k = _parse_strict_int(payload.get("top_k"), "top_k", 10)
        assert top_k is not None
        model = payload.get("model", "sklearn")
        if not isinstance(model, str):
            raise ValueError("Field 'model' must be a string.")
        if model.strip().lower() == "simple_tfidf":
            cuisine_values = prefs.cuisines
            has_cuisine = (
                bool(cuisine_values.strip())
                if isinstance(cuisine_values, str)
                else bool(cuisine_values)
                and any(str(cuisine).strip() for cuisine in cuisine_values)
            )
            if not has_cuisine:
                raise ValueError(
                    "The Simple cuisine TF-IDF strategy requires at least one cuisine preference. "
                    "Select a cuisine or choose another strategy."
                )
        relax = _parse_strict_bool(payload.get("relax_on_empty", _MISSING), "relax_on_empty", False)
        df_recs = system.recommend(prefs, top_k=top_k, model=model, relax_on_empty=relax)
        return 200, {
            "meta": dict(system.last_query_meta_),
            "recommendations": df_recs.to_dict(orient="records"),
        }
    except (ValueError, TypeError) as exc:
        return 400, {"error": str(exc)}


def handle_similar_payload(
    system: RestaurantRecommenderSystem,
    payload: Any,
) -> tuple[int, dict[str, Any]]:
    """Validated request handler for /api/similar."""
    if not isinstance(payload, dict):
        return 400, {"error": "Request JSON body must be a JSON object."}
    try:
        if "restaurant_query" not in payload:
            raise ValueError("Missing required field 'restaurant_query'.")
        rq = payload["restaurant_query"]
        if isinstance(rq, bool) or not isinstance(rq, (int, str)):
            raise ValueError("Field 'restaurant_query' must be an integer Restaurant ID or string name.")
        model = payload.get("model", "sklearn")
        if not isinstance(model, str):
            raise ValueError("Field 'model' must be a string.")
        top_k = _parse_strict_int(payload.get("top_k"), "top_k", 5)
        assert top_k is not None
        if top_k < 1:
            raise ValueError("Field 'top_k' must be >= 1.")
        city = payload.get("city")
        if city is not None and not isinstance(city, str):
            raise ValueError("Field 'city' must be a string or null.")
        same_city = _parse_strict_bool(payload.get("same_city", _MISSING), "same_city", False)
        strict_unique = _parse_strict_bool(payload.get("strict_unique", _MISSING), "strict_unique", False)

        seed, sim_df = system.recommend_similar(
            restaurant_query=rq,
            top_k=top_k,
            model=model,
            city=city,
            same_city=same_city,
            strict_unique=strict_unique,
        )
        return 200, {
            "seed": {
                "Restaurant ID": int(seed["Restaurant ID"]),
                "Restaurant Name": str(seed["Restaurant Name"]),
                "City": str(seed["City_Clean"]),
            },
            "similar": sim_df.to_dict(orient="records"),
        }
    except (ValueError, TypeError) as exc:
        return 400, {"error": str(exc)}


def make_handler(system: RestaurantRecommenderSystem, max_request_bytes: int = MAX_REQUEST_BYTES):
    assert system.df is not None
    cities = sorted(system.df["City_Clean"].unique().tolist())
    page_html = build_demo_html(cities).encode("utf-8")
    api_protector = ApiProtector.from_env()

    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json_body(self) -> tuple[int, Any]:
            ctype = self.headers.get("Content-Type", "")
            media_type = ctype.split(";")[0].strip().lower()
            if media_type != "application/json":
                return 415, {"error": "Unsupported Media Type; expected 'application/json'."}

            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                return 400, {"error": "Missing Content-Length header."}
            try:
                length = int(raw_len)
            except ValueError:
                return 400, {"error": f"Invalid Content-Length header: {raw_len!r}."}
            if length < 0:
                return 400, {"error": "Negative Content-Length is not permitted."}
            if length > max_request_bytes:
                return 413, {"error": f"Payload size ({length} bytes) exceeds limit of {max_request_bytes} bytes."}

            body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = json.loads(body.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return 400, {"error": f"Invalid UTF-8 JSON body: {exc}"}
            return 200, parsed

        def do_GET(self) -> None:
            try:
                self.connection.settimeout(10.0)
                if self.path == "/api/health":
                    rate_status, rate_body = api_protector.check_rate_limit(self.client_address[0])
                    if rate_status != 200:
                        self._send_json(rate_status, rate_body)
                        return
                    self._send_json(
                        200,
                        {
                            "status": "ok",
                            "restaurants": int(len(system.df)),
                            "keras_backend": system.neural_artifacts.get("keras_backend"),
                        },
                    )
                elif self.path == "/api/docs":
                    protection_status, protection_body = api_protector.authorize(
                        self.headers.get("Authorization"),
                        self.client_address[0],
                    )
                    if protection_status != 200:
                        self._send_json(protection_status, protection_body)
                        return
                    self._send_json(200, API_SCHEMA_DOCS)
                elif self.path == "/" or self.path.startswith("/?"):
                    rate_status, rate_body = api_protector.check_rate_limit(self.client_address[0])
                    if rate_status != 200:
                        self._send_json(rate_status, rate_body)
                        return
                    if api_protector.token is not None:
                        self._send_json(
                            404,
                            {"error": "Interactive browser UI is disabled when bearer authentication is enabled. Use an API client with Authorization: Bearer."},
                        )
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.send_header("X-Frame-Options", "DENY")
                    self.send_header("Referrer-Policy", "no-referrer")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header(
                        "Content-Security-Policy",
                        "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'",
                    )
                    self.send_header("Content-Length", str(len(page_html)))
                    self.end_headers()
                    self.wfile.write(page_html)
                else:
                    self._send_json(404, {"error": f"Unknown route: {self.path}"})
            except Exception as exc:  # noqa: BLE001 — controlled server error boundary
                logger.exception("Unhandled GET error")
                self._send_json(500, {"error": f"Internal server error: {type(exc).__name__}"})

        def do_POST(self) -> None:
            try:
                if self.path not in {"/api/recommend", "/api/similar"}:
                    self._send_json(404, {"error": f"Unknown route: {self.path}"})
                    return
                protection_status, protection_body = api_protector.authorize(
                    self.headers.get("Authorization"),
                    self.client_address[0],
                )
                if protection_status != 200:
                    self._send_json(protection_status, protection_body)
                    return
                self.connection.settimeout(10.0)
                read_status, parsed_or_err = self._read_json_body()
                if read_status != 200:
                    self._send_json(read_status, parsed_or_err)
                    return

                if self.path == "/api/recommend":
                    code, resp = handle_recommend_payload(system, parsed_or_err)
                else:
                    code, resp = handle_similar_payload(system, parsed_or_err)
                self._send_json(code, resp)
            except TimeoutError:
                self._send_json(408, {"error": "Request body timed out."})
            except Exception as exc:  # noqa: BLE001 — controlled server error boundary
                logger.exception("Unhandled POST error")
                self._send_json(500, {"error": f"Internal server error: {type(exc).__name__}"})

        def log_message(self, format: str, *args: Any) -> None:
            logger.info(format, *args)

    return Handler


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Task 2 Restaurant Recommender Web Demo & API")
    parser.add_argument("--artifacts", type=str, default=None, help="Load verified serialized artifact directory")
    parser.add_argument("--epochs", type=int, default=15, help="Epochs if fitting from scratch")
    parser.add_argument("--port", type=int, default=8000, help="HTTP server port")
    parser.add_argument(
        "--host",
        type=str,
        default=os.environ.get("RESTAURANT_API_HOST", "127.0.0.1"),
        help="Bind address (non-loopback requires bearer token and declared TLS proxy termination)",
    )
    args = parser.parse_args()

    api_token = os.environ.get("RESTAURANT_API_TOKEN")
    if not is_loopback_host(args.host):
        if not api_token or len(api_token.encode("utf-8")) < 32:
            parser.error("Non-loopback binding requires RESTAURANT_API_TOKEN with at least 32 bytes.")
        if os.environ.get("RESTAURANT_API_TLS_TERMINATED") != "1":
            parser.error(
                "Non-loopback binding requires RESTAURANT_API_TLS_TERMINATED=1 after "
                "configuring a TLS-terminating reverse proxy. This server does not provide HTTPS."
            )

    art_path = Path(args.artifacts) if args.artifacts else None
    if art_path and (art_path / "metadata.json").exists():
        rec = RestaurantRecommenderSystem.load(art_path)
    else:
        rec = RestaurantRecommenderSystem(random_state=42).fit(epochs=args.epochs)

    server = ThreadingHTTPServer((args.host, args.port), make_handler(rec))
    print(f"Serving Task 2 Demo UI & API on http://{args.host}:{args.port}")
    server.serve_forever()
