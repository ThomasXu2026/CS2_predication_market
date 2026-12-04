"""Match out-of-time CS2 predictions to pre-start Polymarket and Kalshi prices.

Public, unauthenticated APIs are used.  A market observation is retained only
when team pair, calendar date (within one day), and map order match a test row,
and when a price timestamp is no later than the scheduled market start.
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "empirical"
PREDICTIONS = OUT / "test_predictions.csv"
MODEL_METRICS = OUT / "metrics.json"
POLY_EVENTS_CACHE = OUT / "polymarket_cs2_events.json"
KALSHI_MARKETS_CACHE = OUT / "kalshi_cs2_map_markets.json"
MATCHED_OUT = OUT / "market_matched_predictions.csv"
SUMMARY_OUT = OUT / "market_benchmark.json"

POLY_EVENTS = "https://gamma-api.polymarket.com/events"
POLY_HISTORY = "https://clob.polymarket.com/prices-history"
KALSHI_MARKETS = "https://external-api.kalshi.com/trade-api/v2/markets"
KALSHI_BASE = "https://external-api.kalshi.com/trade-api/v2"

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "CS2-course-research/1.0"})


ALIASES = {
    "natusvincere": "navi",
    "navijunior": "navijunior",
    "virtuspro": "virtuspro",
    "vp": "virtuspro",
    "g2esports": "g2",
    "g2": "g2",
    "teamliquid": "liquid",
    "liquid": "liquid",
    "teamvitality": "vitality",
    "vitality": "vitality",
    "teamspirit": "spirit",
    "spirit": "spirit",
    "themongolz": "mongolz",
    "mongolz": "mongolz",
    "ninjasinpyjamas": "nip",
    "nip": "nip",
    "mouz": "mouz",
    "mousesports": "mouz",
    "furiacs": "furia",
    "furia": "furia",
    "fazeclan": "faze",
    "faze": "faze",
    "falconsesports": "falcons",
    "teamfalcons": "falcons",
    "falcons": "falcons",
}


def get_json(url: str, params: dict[str, Any], retries: int = 6) -> Any:
    for attempt in range(retries):
        response = SESSION.get(url, params=params, timeout=60)
        if response.status_code == 200:
            return response.json()
        if response.status_code in {429, 500, 502, 503, 504}:
            time.sleep(1.5 * (attempt + 1))
            continue
        return {"_status": response.status_code, "_text": response.text[:500]}
    raise RuntimeError(f"API failed after retries: {url}")


def dt(value: str | None) -> datetime | None:
    if not value:
        return None
    value = value.replace(" ", "T").replace("Z", "+00:00")
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def canonical_team(name: str) -> str:
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    text = re.sub(r"\b(counter[- ]?strike|cs2|team)\b", "", text)
    text = re.sub(r"[^a-z0-9]", "", text)
    return ALIASES.get(text, text)


def pair_key(a: str, b: str) -> tuple[str, str]:
    return tuple(sorted((canonical_team(a), canonical_team(b))))


def parse_poly_teams(title: str) -> tuple[str, str] | None:
    match = re.search(r"Counter-Strike:\s*(.+?)\s+vs\.?\s+(.+?)\s*\(BO\d\)", title, re.I)
    return (match.group(1).strip(), match.group(2).strip()) if match else None


def load_predictions() -> tuple[pd.DataFrame, str]:
    pred = pd.read_csv(PREDICTIONS)
    pred["start_date"] = pd.to_datetime(pred["start_date"], utc=True)
    pred["pair"] = [pair_key(a, b) for a, b in zip(pred.team_a, pred.team_b)]
    metrics = json.loads(MODEL_METRICS.read_text(encoding="utf-8"))
    best = metrics["best_classifier"]
    pred["model_probability"] = pred[f"p_{best}"]
    return pred, best


def collect_polymarket(start: datetime, end: datetime, refresh: bool = False) -> list[dict]:
    if POLY_EVENTS_CACHE.exists() and not refresh:
        return json.loads(POLY_EVENTS_CACHE.read_text(encoding="utf-8"))
    events: list[dict] = []
    offset = 0
    while True:
        params = {
            "limit": 100,
            "offset": offset,
            "closed": "true",
            "series_id": 10310,
            "end_date_min": (start - timedelta(days=1)).isoformat().replace("+00:00", "Z"),
            "end_date_max": (end + timedelta(days=2)).isoformat().replace("+00:00", "Z"),
            "order": "endDate",
            "ascending": "false",
        }
        page = get_json(POLY_EVENTS, params)
        if not isinstance(page, list) or not page:
            break
        events.extend(page)
        offset += len(page)
        if len(page) < 100:
            break
        time.sleep(0.12)
    POLY_EVENTS_CACHE.write_text(json.dumps(events), encoding="utf-8")
    return events


def collect_kalshi(start: datetime, end: datetime, refresh: bool = False) -> list[dict]:
    if KALSHI_MARKETS_CACHE.exists() and not refresh:
        return json.loads(KALSHI_MARKETS_CACHE.read_text(encoding="utf-8"))
    markets: list[dict] = []
    cursor = None
    while True:
        params: dict[str, Any] = {
            "limit": 1000,
            "series_ticker": "KXCS2MAP",
            "status": "settled",
            "min_settled_ts": int((start - timedelta(days=1)).timestamp()),
            "max_settled_ts": int((end + timedelta(days=3)).timestamp()),
        }
        if cursor:
            params["cursor"] = cursor
        page = get_json(KALSHI_MARKETS, params)
        batch = page.get("markets", []) if isinstance(page, dict) else []
        markets.extend(batch)
        cursor = page.get("cursor") if isinstance(page, dict) else None
        if not cursor or not batch:
            break
        time.sleep(0.12)
    KALSHI_MARKETS_CACHE.write_text(json.dumps(markets), encoding="utf-8")
    return markets


def latest_poly_price(token: str, market_open: datetime, game_start: datetime) -> tuple[float, datetime] | None:
    start = max(market_open, game_start - timedelta(hours=48))
    params = {
        "market": token,
        "startTs": int(start.timestamp()),
        "endTs": int(game_start.timestamp()),
        "fidelity": 1,
    }
    history = get_json(POLY_HISTORY, params).get("history", [])
    usable = [(float(x["p"]), datetime.fromtimestamp(int(x["t"]), timezone.utc)) for x in history]
    usable = [x for x in usable if x[1] <= game_start]
    return usable[-1] if usable else None


def _kalshi_candle_price(candle: dict) -> float | None:
    price = candle.get("price", {}).get("close_dollars")
    if price not in {None, ""}:
        return float(price)
    bid = candle.get("yes_bid", {}).get("close_dollars")
    ask = candle.get("yes_ask", {}).get("close_dollars")
    if bid not in {None, ""} and ask not in {None, ""}:
        return (float(bid) + float(ask)) / 2
    return None


def latest_kalshi_price(ticker: str, market_open: datetime, game_start: datetime) -> tuple[float, datetime] | None:
    start = max(market_open, game_start - timedelta(hours=48))
    params = {
        "start_ts": int(start.timestamp()),
        "end_ts": int(game_start.timestamp()),
        "period_interval": 1,
    }
    urls = [
        f"{KALSHI_BASE}/series/KXCS2MAP/markets/{ticker}/candlesticks",
        f"{KALSHI_BASE}/historical/markets/{ticker}/candlesticks",
    ]
    candles: list[dict] = []
    for url in urls:
        result = get_json(url, params)
        candles = result.get("candlesticks", []) if isinstance(result, dict) else []
        if candles:
            break
    usable = []
    for candle in candles:
        when = datetime.fromtimestamp(int(candle["end_period_ts"]), timezone.utc)
        price = _kalshi_candle_price(candle)
        if price is not None and when <= game_start:
            usable.append((price, when))
    return usable[-1] if usable else None


def candidate_predictions(pred: pd.DataFrame, pair: tuple[str, str], start: datetime, map_order: int) -> pd.DataFrame:
    date_delta = (pred.start_date.dt.date - start.date()).apply(lambda x: abs(x.days))
    return pred[(pred.pair == pair) & (pred.map_order == map_order) & (date_delta <= 1)].copy()


def match_polymarket(pred: pd.DataFrame, events: list[dict]) -> list[dict]:
    pending: list[tuple[pd.Series, dict, int, list[str], datetime, datetime]] = []
    seen: set[tuple[str, str]] = set()
    for event in events:
        teams = parse_poly_teams(event.get("title", ""))
        if not teams:
            continue
        pair = pair_key(*teams)
        for market in event.get("markets", []):
            if market.get("sportsMarketType") != "child_moneyline":
                continue
            map_match = re.search(r"Map\s+(\d+)\s+Winner", market.get("question", ""), re.I)
            if not map_match:
                continue
            map_order = int(map_match.group(1))
            game_start = dt(market.get("gameStartTime"))
            market_open = dt(market.get("startDate"))
            if not game_start or not market_open:
                continue
            candidates = candidate_predictions(pred, pair, game_start, map_order)
            if candidates.empty:
                continue
            candidates["date_distance"] = (candidates.start_date.dt.date - game_start.date()).apply(lambda x: abs(x.days))
            row = candidates.sort_values(["date_distance", "match_id"]).iloc[0]
            key = (str(row.match_id), str(map_order))
            if key in seen:
                continue
            outcomes = json.loads(market["outcomes"])
            team_a_key = canonical_team(row.team_a)
            outcome_keys = [canonical_team(x) for x in outcomes]
            if team_a_key not in outcome_keys:
                continue
            idx = outcome_keys.index(team_a_key)
            pending.append((row, market, idx, outcomes, game_start, market_open))
            seen.add(key)

    def process(item):
        row, market, idx, outcomes, game_start, market_open = item
        token = json.loads(market["clobTokenIds"])[idx]
        price = latest_poly_price(token, market_open, game_start)
        if not price:
            return None
        probability, price_time = price
        if not 0 < probability < 1:
            return None
        return {
                "source": "Polymarket",
                "match_id": row.match_id,
                "map_order": int(row.map_order),
                "map_name": row.map_name,
                "team_a": row.team_a,
                "team_b": row.team_b,
                "market_team_1": outcomes[0],
                "market_team_2": outcomes[1],
                "game_start": game_start.isoformat(),
                "price_time": price_time.isoformat(),
                "minutes_before_start": (game_start - price_time).total_seconds() / 60,
                "market_probability": float(probability),
                "model_probability": float(row.model_probability),
                "actual": int(row.target_win),
                "market_id": market["id"],
                "market_slug": market.get("slug"),
                "volume": float(market.get("volume") or 0),
        }

    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = [pool.submit(process, item) for item in pending]
        for future in as_completed(futures):
            result = future.result()
            if result:
                rows.append(result)
    return rows


def _kalshi_map_order(event_ticker: str) -> int | None:
    match = re.search(r"-(\d+)$", event_ticker)
    return int(match.group(1)) if match else None


def match_kalshi(pred: pd.DataFrame, markets: list[dict]) -> list[dict]:
    groups: defaultdict[str, list[dict]] = defaultdict(list)
    for market in markets:
        groups[market["event_ticker"]].append(market)
    pending: list[tuple[pd.Series, list[dict], dict[str, dict], list[str], datetime, int]] = []
    seen: set[tuple[str, str]] = set()
    for event_ticker, group in groups.items():
        map_order = _kalshi_map_order(event_ticker)
        if not map_order or len(group) < 2:
            continue
        # One binary Yes market is normally listed for each competitor.
        by_team = {canonical_team(x.get("yes_sub_title", "")): x for x in group if x.get("yes_sub_title")}
        if len(by_team) < 2:
            continue
        team_names = [x.get("yes_sub_title") for x in group if x.get("yes_sub_title")]
        pair = pair_key(team_names[0], team_names[1])
        game_start = dt(group[0].get("occurrence_datetime"))
        if not game_start:
            continue
        candidates = candidate_predictions(pred, pair, game_start, map_order)
        if candidates.empty:
            continue
        candidates["date_distance"] = (candidates.start_date.dt.date - game_start.date()).apply(lambda x: abs(x.days))
        row = candidates.sort_values(["date_distance", "match_id"]).iloc[0]
        key = (str(row.match_id), str(map_order))
        if key in seen:
            continue
        team_a_key = canonical_team(row.team_a)
        team_b_key = canonical_team(row.team_b)
        if team_a_key not in by_team and team_b_key not in by_team:
            continue
        pending.append((row, group, by_team, team_names, game_start, map_order))
        seen.add(key)

    def process(item):
        row, group, by_team, team_names, game_start, map_order = item
        team_a_key = canonical_team(row.team_a)
        team_b_key = canonical_team(row.team_b)
        quotes: dict[str, tuple[float, datetime, dict]] = {}
        for team_key in (team_a_key, team_b_key):
            market = by_team.get(team_key)
            market_open = dt(market.get("open_time")) if market else None
            if not market or not market_open:
                continue
            quote = latest_kalshi_price(market["ticker"], market_open, game_start)
            if quote:
                quotes[team_key] = (quote[0], quote[1], market)
        if team_a_key in quotes and team_b_key in quotes:
            pa, pb = quotes[team_a_key][0], quotes[team_b_key][0]
            probability = pa / (pa + pb) if pa + pb > 0 else None
            price_time = min(quotes[team_a_key][1], quotes[team_b_key][1])
            market = quotes[team_a_key][2]
            volume = sum(float(x[2].get("volume_fp") or 0) for x in quotes.values())
        elif team_a_key in quotes:
            probability, price_time, market = quotes[team_a_key]
            volume = float(market.get("volume_fp") or 0)
        elif team_b_key in quotes:
            pb, price_time, market = quotes[team_b_key]
            probability = 1 - pb
            volume = float(market.get("volume_fp") or 0)
        else:
            return None
        if not 0 < probability < 1:
            return None
        return {
            "source": "Kalshi",
            "match_id": row.match_id,
            "map_order": map_order,
            "map_name": row.map_name,
            "team_a": row.team_a,
            "team_b": row.team_b,
            "market_team_1": team_names[0],
            "market_team_2": team_names[1],
            "game_start": game_start.isoformat(),
            "price_time": price_time.isoformat(),
            "minutes_before_start": (game_start - price_time).total_seconds() / 60,
            "market_probability": float(probability),
            "model_probability": float(row.model_probability),
            "actual": int(row.target_win),
            "market_id": group[0]["event_ticker"],
            "market_slug": market["ticker"],
            "volume": volume,
        }

    rows: list[dict] = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures = [pool.submit(process, item) for item in pending]
        for future in as_completed(futures):
            result = future.result()
            if result:
                rows.append(result)
    return rows


def probability_metrics(y: pd.Series, p: pd.Series) -> dict[str, float]:
    clipped = np.clip(np.asarray(p, dtype=float), 1e-5, 1 - 1e-5)
    y_arr = np.asarray(y, dtype=int)
    result = {
        "maps": int(len(y_arr)),
        "accuracy": float(accuracy_score(y_arr, clipped >= 0.5)),
        "log_loss": float(log_loss(y_arr, clipped, labels=[0, 1])),
        "brier": float(brier_score_loss(y_arr, clipped)),
    }
    result["auc"] = float(roc_auc_score(y_arr, clipped)) if len(np.unique(y_arr)) == 2 else float("nan")
    return result


def summarize(matched: pd.DataFrame, total_test_maps: int, best_model: str) -> dict:
    sources = {}
    for source, frame in matched.groupby("source"):
        result = {
            "coverage_of_test_maps": float(len(frame) / total_test_maps),
            "median_minutes_before_start": float(frame.minutes_before_start.median()),
            "total_reported_volume": float(frame.volume.sum()),
            "market": probability_metrics(frame.actual, frame.market_probability),
            "model_same_maps": probability_metrics(frame.actual, frame.model_probability),
        }
        tiered = frame[frame.get("tier", pd.Series(index=frame.index, dtype=str)).isin(["S", "A"])]
        if len(tiered) >= 20:
            result["liquipedia_sa_subset"] = {
                "s_maps": int((tiered.tier == "S").sum()),
                "a_maps": int((tiered.tier == "A").sum()),
                "market": probability_metrics(tiered.actual, tiered.market_probability),
                "model_same_maps": probability_metrics(tiered.actual, tiered.model_probability),
            }
        sources[source] = result
    return {
        "method": "last available public price at or before scheduled start; complementary prices normalized",
        "matching": "canonical team pair, map order, and calendar date within one day",
        "model": best_model,
        "total_test_maps": int(total_test_maps),
        "sources": sources,
    }


def make_chart(summary: dict) -> None:
    labels, model_loss, market_loss, model_brier, market_brier = [], [], [], [], []
    for source, values in summary["sources"].items():
        labels.append(f"{source}\n(n={values['market']['maps']})")
        model_loss.append(values["model_same_maps"]["log_loss"])
        market_loss.append(values["market"]["log_loss"])
        model_brier.append(values["model_same_maps"]["brier"])
        market_brier.append(values["market"]["brier"])
    x = np.arange(len(labels))
    width = 0.34
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5))
    axes[0].bar(x - width / 2, model_loss, width, label="Our model", color="#2878B5")
    axes[0].bar(x + width / 2, market_loss, width, label="Market", color="#17A2A4")
    axes[0].set_title("Log Loss on identical maps")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("Lower is better")
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(x - width / 2, model_brier, width, label="Our model", color="#2878B5")
    axes[1].bar(x + width / 2, market_brier, width, label="Market", color="#17A2A4")
    axes[1].set_title("Brier Score on identical maps")
    axes[1].set_xticks(x, labels)
    axes[1].set_ylabel("Lower is better")
    axes[1].grid(axis="y", alpha=0.25)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="upper center", ncol=2, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    fig.savefig(OUT / "market_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main(refresh: bool = False) -> None:
    pred, best_model = load_predictions()
    start, end = pred.start_date.min().to_pydatetime(), pred.start_date.max().to_pydatetime()
    poly_events = collect_polymarket(start, end, refresh=refresh)
    kalshi_markets = collect_kalshi(start, end, refresh=refresh)
    poly_rows = match_polymarket(pred, poly_events)
    kalshi_rows = match_kalshi(pred, kalshi_markets)
    matched = pd.DataFrame(poly_rows + kalshi_rows)
    if matched.empty:
        raise RuntimeError("No market rows matched the model test set")
    matched = matched.sort_values(["source", "game_start", "match_id", "map_order"])
    matched.to_csv(MATCHED_OUT, index=False)
    summary = summarize(matched, len(pred), best_model)
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    make_chart(summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
