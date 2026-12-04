"""Leakage-safe empirical backtest on the bundled public CS2 SQLite snapshot.

The source database is distributed by Aokua/csgopred.  This script uses only
facts available before each match: historical map outcomes and scores.  All
maps in the same series are featurized from the same pre-series state, then the
state is updated after the series ends.
"""

from __future__ import annotations

import json
import math
import sqlite3
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "external" / "aokua_csgopred" / "data" / "csgopred.db"
OUT = ROOT / "output" / "empirical"
CS2_START = "2023-09-27"
WINDOW = 10

S_TIER_2026 = {
    "PGL Astana 2026",
    "IEM Atlanta 2026",
    "CS Asia Championships 2026",
    "IEM Cologne Major 2026",
    "IEM Cologne Major 2026 Stage 1",
    "IEM Cologne Major 2026 Stage 2",
    "BLAST Bounty 2026 Season 2",
    "BLAST Bounty 2026 Season 2 Finals",
    "Esports World Cup 2026",
    "BLAST Open Porto 2026",
    "FISSURE Playground 3",
    "StarLadder StarSeries Fall 2026",
    "ESL Pro League Season 24",
    "Thunderpick World Championship 2026",
    "PGL Masters Bucharest 2026",
}

A_TIER_2026 = {
    "Asian Champions League 2026",
    "Stake Ranked Episode 2",
    "XSE Pro League Guangzhou 2026",
    "Stake Ranked Episode 3",
    "Logitech G Play Connect 2026",
    "1win Private Club Season 1",
    "1win Private Club Season 2",
    "Stake Ranked Episode 4",
}


def event_tier(event: str, when: pd.Timestamp) -> str:
    """Return externally verified 2026 Liquipedia tier for exact event names."""
    if when.year != 2026:
        return "Unlabeled"
    if event in S_TIER_2026:
        return "S"
    if event in A_TIER_2026:
        return "A"
    return "Unlabeled"


@dataclass
class History:
    margins: deque[float] = field(default_factory=lambda: deque(maxlen=WINDOW))
    wins: deque[int] = field(default_factory=lambda: deque(maxlen=WINDOW))

    def summarize(self) -> dict[str, float]:
        margins = np.asarray(self.margins, dtype=float)
        wins = np.asarray(self.wins, dtype=float)
        n = len(margins)
        if n == 0:
            return {
                "win_rate": np.nan,
                "avg_margin": np.nan,
                "score_spread": np.nan,
                "dominance_rate": np.nan,
                "close_rate": np.nan,
                "score_volatility": np.nan,
                "margin_trend": np.nan,
                "history_n": 0.0,
            }
        trend = 0.0
        if n >= 3:
            trend = float(np.polyfit(np.arange(n, dtype=float), margins, 1)[0])
        return {
            "win_rate": float(wins.mean()),
            "avg_margin": float(margins.mean()),
            "score_spread": float(np.abs(margins).mean()),
            "dominance_rate": float((margins >= 7).mean()),
            "close_rate": float((np.abs(margins) <= 2).mean()),
            "score_volatility": float(margins.std(ddof=0)),
            "margin_trend": trend,
            "history_n": float(n),
        }

    def add(self, margin: float) -> None:
        self.margins.append(float(margin))
        self.wins.append(int(margin > 0))


def load_maps() -> pd.DataFrame:
    query = """
    SELECT m.match_id, m.start_date, m.event, m.format, m.team_a, m.team_b,
           m.score_a AS series_score_a, m.score_b AS series_score_b,
           m.stars, mp.map_order, mp.map_name, mp.score_a, mp.score_b,
           mp.winner
    FROM maps AS mp
    JOIN matches AS m USING (match_id)
    WHERE m.start_date >= ?
    ORDER BY m.start_date, m.match_id, mp.map_order
    """
    with sqlite3.connect(DB_PATH) as con:
        df = pd.read_sql_query(query, con, params=(CS2_START,))
    df["start_date"] = pd.to_datetime(df["start_date"], utc=True, errors="coerce")
    for col in ["team_a", "team_b", "map_name"]:
        df[col] = df[col].astype(str).str.strip()
    df["map_name"] = df["map_name"].replace({"Dust II": "Dust2"})
    valid = (
        df["start_date"].notna()
        & df["team_a"].ne("")
        & df["team_b"].ne("")
        & df["team_a"].ne(df["team_b"])
        & df["score_a"].ne(df["score_b"])
        & (df[["score_a", "score_b"]].max(axis=1) >= 13)
    )
    df = df.loc[valid].copy()

    # Some source map rows reverse the score order relative to matches.team_a/
    # team_b.  Determine orientation only when the retained maps form a complete
    # series and their win counts exactly reproduce the official series score.
    oriented: list[pd.DataFrame] = []
    for _, group in df.groupby("match_id", sort=False):
        series_a = int(group.series_score_a.iloc[0])
        series_b = int(group.series_score_b.iloc[0])
        if len(group) != series_a + series_b:
            continue
        raw_a = int((group.score_a > group.score_b).sum())
        raw_b = int((group.score_b > group.score_a).sum())
        if (raw_a, raw_b) == (series_a, series_b):
            oriented.append(group)
        elif (raw_a, raw_b) == (series_b, series_a):
            swapped = group.copy()
            swapped[["score_a", "score_b"]] = swapped[["score_b", "score_a"]].to_numpy()
            oriented.append(swapped)
    if not oriented:
        raise RuntimeError("No map series passed orientation validation")
    result = pd.concat(oriented, ignore_index=True)
    result["margin"] = result["score_a"] - result["score_b"]
    result["target_win"] = (result["margin"] > 0).astype(int)
    return result.sort_values(["start_date", "match_id", "map_order"]).reset_index(drop=True)


def _diff(a: dict[str, float], b: dict[str, float], prefix: str) -> dict[str, float]:
    return {f"{prefix}_{key}_diff": a[key] - b[key] for key in a}


def build_features(raw: pd.DataFrame) -> pd.DataFrame:
    overall: defaultdict[str, History] = defaultdict(History)
    by_map: defaultdict[tuple[str, str], History] = defaultdict(History)
    elo: defaultdict[str, float] = defaultdict(lambda: 1500.0)
    rows: list[dict[str, object]] = []

    for _, series in raw.groupby("match_id", sort=False):
        first = series.iloc[0]
        team_a, team_b = first["team_a"], first["team_b"]
        elo_a, elo_b = elo[team_a], elo[team_b]

        for row in series.itertuples(index=False):
            oa, ob = overall[team_a].summarize(), overall[team_b].summarize()
            ma = by_map[(team_a, row.map_name)].summarize()
            mb = by_map[(team_b, row.map_name)].summarize()
            record: dict[str, object] = {
                "match_id": row.match_id,
                "start_date": row.start_date,
                "event": row.event,
                "tier": event_tier(str(row.event), row.start_date),
                "format": row.format,
                "stars": row.stars,
                "team_a": team_a,
                "team_b": team_b,
                "map_order": row.map_order,
                "map_name": row.map_name,
                "score_a": row.score_a,
                "score_b": row.score_b,
                "target_win": row.target_win,
                "target_margin": row.margin,
                "elo_diff": elo_a - elo_b,
            }
            record.update(_diff(oa, ob, "overall"))
            record.update(_diff(ma, mb, "map"))
            rows.append(record)

        # Update only after every map in the series has been featurized.
        series_wins_a = 0
        series_wins_b = 0
        for row in series.itertuples(index=False):
            margin = float(row.margin)
            overall[team_a].add(margin)
            overall[team_b].add(-margin)
            by_map[(team_a, row.map_name)].add(margin)
            by_map[(team_b, row.map_name)].add(-margin)
            series_wins_a += int(margin > 0)
            series_wins_b += int(margin < 0)

        actual_a = 1.0 if series_wins_a > series_wins_b else 0.0
        expected_a = 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))
        change = 24.0 * (actual_a - expected_a)
        elo[team_a] += change
        elo[team_b] -= change

    return pd.DataFrame(rows)


def split_by_match_time(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    matches = df[["match_id", "start_date"]].drop_duplicates().sort_values("start_date")
    n = len(matches)
    train_ids = set(matches.iloc[: int(n * 0.70)]["match_id"])
    val_ids = set(matches.iloc[int(n * 0.70) : int(n * 0.85)]["match_id"])
    test_ids = set(matches.iloc[int(n * 0.85) :]["match_id"])
    train = df[df.match_id.isin(train_ids)].copy()
    val = df[df.match_id.isin(val_ids)].copy()
    test = df[df.match_id.isin(test_ids)].copy()
    meta = {
        "train_end": train.start_date.max().isoformat(),
        "validation_start": val.start_date.min().isoformat(),
        "validation_end": val.start_date.max().isoformat(),
        "test_start": test.start_date.min().isoformat(),
        "test_end": test.start_date.max().isoformat(),
    }
    return train, val, test, meta


def classification_metrics(y: pd.Series, p: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y, p >= 0.5)),
        "auc": float(roc_auc_score(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "brier": float(brier_score_loss(y, p)),
    }


def regression_metrics(y: pd.Series, pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(math.sqrt(mean_squared_error(y, pred))),
        "r2": float(r2_score(y, pred)),
        "direction_accuracy": float(accuracy_score(y > 0, pred > 0)),
    }


def fit_and_evaluate(df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    train, val, test, split_meta = split_by_match_time(df)
    feature_cols = [
        "elo_diff",
        *[c for c in df.columns if c.startswith("overall_")],
        *[c for c in df.columns if c.startswith("map_") and c.endswith("_diff")],
    ]
    baseline_cols = ["elo_diff"]
    models = {
        "Elo logistic baseline": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000)),
        ]),
        "Score-history logistic": Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(C=0.5, max_iter=3000)),
        ]),
        "Score-history gradient boosting": Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", HistGradientBoostingClassifier(
                learning_rate=0.05, max_iter=250, max_leaf_nodes=15,
                l2_regularization=1.0, random_state=42,
            )),
        ]),
    }
    results: dict[str, dict] = {}
    predictions = test[[
        "match_id", "start_date", "event", "tier", "stars", "team_a", "team_b",
        "map_order", "map_name", "score_a", "score_b", "target_win", "target_margin",
    ]].copy()
    for name, model in models.items():
        cols = baseline_cols if name.startswith("Elo") else feature_cols
        fit = pd.concat([train, val], ignore_index=True)
        model.fit(fit[cols], fit.target_win)
        p = model.predict_proba(test[cols])[:, 1]
        results[name] = classification_metrics(test.target_win, p)
        predictions[f"p_{name}"] = p

    regressors = {
        "Score-history ridge": TransformedTargetRegressor(
            regressor=Pipeline([
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
                ("model", Ridge(alpha=10.0)),
            ]),
            transformer=StandardScaler(),
        ),
        "Score-history gradient boosting": Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("model", HistGradientBoostingRegressor(
                learning_rate=0.05, max_iter=250, max_leaf_nodes=15,
                l2_regularization=1.0, random_state=42,
            )),
        ]),
    }
    fit = pd.concat([train, val], ignore_index=True)
    reg_results: dict[str, dict] = {}
    for name, model in regressors.items():
        model.fit(fit[feature_cols], fit.target_margin)
        pred = model.predict(test[feature_cols])
        reg_results[name] = regression_metrics(test.target_margin, pred)
        predictions[f"margin_{name}"] = pred

    best_class = min(results, key=lambda x: results[x]["log_loss"])
    best_reg = min(reg_results, key=lambda x: reg_results[x]["mae"])
    high = predictions[predictions.stars >= 2]
    high_metrics = None
    if len(high) >= 30:
        high_metrics = classification_metrics(high.target_win, high[f"p_{best_class}"])
        high_metrics.update({f"score_{k}": v for k, v in regression_metrics(
            high.target_margin, high[f"margin_{best_reg}"]
        ).items()})
        high_metrics["maps"] = int(len(high))

    tiered = predictions[predictions.tier.isin(["S", "A"])]
    tier_metrics = None
    if len(tiered) >= 30:
        tier_metrics = classification_metrics(tiered.target_win, tiered[f"p_{best_class}"])
        tier_metrics.update({f"score_{k}": v for k, v in regression_metrics(
            tiered.target_margin, tiered[f"margin_{best_reg}"]
        ).items()})
        tier_metrics["maps"] = int(len(tiered))
        tier_metrics["s_maps"] = int((tiered.tier == "S").sum())
        tier_metrics["a_maps"] = int((tiered.tier == "A").sum())

    summary = {
        "source": "Aokua/csgopred public SQLite snapshot",
        "source_period": {
            "start": df.start_date.min().isoformat(),
            "end": df.start_date.max().isoformat(),
        },
        "rows": {
            "maps": int(len(df)),
            "matches": int(df.match_id.nunique()),
            "teams": int(pd.unique(pd.concat([df.team_a, df.team_b])).size),
            "events": int(df.event.nunique()),
            "train_maps": int(len(train)),
            "validation_maps": int(len(val)),
            "test_maps": int(len(test)),
        },
        "split": split_meta,
        "classification": results,
        "regression": reg_results,
        "best_classifier": best_class,
        "best_regressor": best_reg,
        "high_profile_proxy": high_metrics,
        "liquipedia_sa_2026_test_subset": tier_metrics,
        "features": feature_cols,
        "data_quality": {
            "valid_map_share": float(len(df) / 14449.0),
            "definition": "completed CS2 maps with non-tied score and winning score >= 13",
            "high_profile_definition": "HLTV match stars >= 2; not a Liquipedia S/A label",
            "tier_definition": "Exact 2026 event names matched to Liquipedia S-Tier and A-Tier catalogs; qualifiers excluded",
        },
    }
    return summary, predictions


def make_figures(summary: dict, predictions: pd.DataFrame) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    class_df = pd.DataFrame(summary["classification"]).T
    reg_df = pd.DataFrame(summary["regression"]).T

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    class_df[["log_loss", "brier"]].plot.bar(ax=axes[0], color=["#1F77B4", "#17A2A4"])
    axes[0].set_title("Chronological test: probability metrics")
    axes[0].set_ylabel("Lower is better")
    axes[0].tick_params(axis="x", rotation=18)
    axes[0].grid(axis="y", alpha=0.25)
    reg_df[["mae", "rmse"]].plot.bar(ax=axes[1], color=["#E67E22", "#6C7A89"])
    axes[1].set_title("Chronological test: score-margin error")
    axes[1].set_ylabel("Rounds")
    axes[1].tick_params(axis="x", rotation=18)
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "empirical_metrics.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    best = summary["best_regressor"]
    actual = predictions.target_margin.to_numpy()
    pred = predictions[f"margin_{best}"].to_numpy()
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    ax.scatter(actual, pred, alpha=0.18, s=14, color="#1F77B4", edgecolor="none")
    lim = max(abs(actual).max(), abs(pred).max())
    ax.plot([-lim, lim], [-lim, lim], linestyle="--", color="#E67E22", linewidth=1.5)
    ax.axhline(0, color="#6C7A89", linewidth=0.8)
    ax.axvline(0, color="#6C7A89", linewidth=0.8)
    ax.set_xlabel("Actual Team A round difference")
    ax.set_ylabel("Predicted Team A round difference")
    ax.set_title("Out-of-time score-difference predictions")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "score_scatter.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    raw = load_maps()
    features = build_features(raw)
    summary, predictions = fit_and_evaluate(features)
    OUT.mkdir(parents=True, exist_ok=True)
    features.to_parquet(OUT / "map_features.parquet", index=False)
    predictions.to_csv(OUT / "test_predictions.csv", index=False)
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    make_figures(summary, predictions)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
