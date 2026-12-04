from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_MAP_COLUMNS = {
    "match_id",
    "match_start_time",
    "map_name",
    "team_a",
    "team_b",
    "team_a_score",
    "team_b_score",
}


def to_team_map_history(maps: pd.DataFrame) -> pd.DataFrame:
    """Convert one map row into one perspective row for each participating team."""
    missing = REQUIRED_MAP_COLUMNS.difference(maps.columns)
    if missing:
        raise ValueError(f"Map history is missing columns: {sorted(missing)}")
    frame = maps.copy()
    frame["match_start_time"] = pd.to_datetime(frame.match_start_time, errors="raise")

    a = pd.DataFrame(
        {
            "match_id": frame.match_id,
            "match_start_time": frame.match_start_time,
            "map_name": frame.map_name,
            "team": frame.team_a,
            "opponent": frame.team_b,
            "round_diff": frame.team_a_score - frame.team_b_score,
        }
    )
    b = pd.DataFrame(
        {
            "match_id": frame.match_id,
            "match_start_time": frame.match_start_time,
            "map_name": frame.map_name,
            "team": frame.team_b,
            "opponent": frame.team_a,
            "round_diff": frame.team_b_score - frame.team_a_score,
        }
    )
    result = pd.concat([a, b], ignore_index=True)
    result["score_spread"] = result.round_diff.abs()
    result["dominant_win"] = (result.round_diff >= 5).astype(int)
    result["close_game"] = (result.round_diff.abs() <= 2).astype(int)
    return result.sort_values(["match_start_time", "match_id", "team"]).reset_index(drop=True)


def score_form_summary(
    team_history: pd.DataFrame,
    team: str,
    as_of: str | pd.Timestamp,
    map_name: str | None = None,
    window: int = 20,
) -> dict[str, float]:
    """Calculate score-form features using only observations strictly before as_of."""
    cutoff = pd.Timestamp(as_of)
    eligible = team_history.loc[
        (team_history.team == team) & (team_history.match_start_time < cutoff)
    ]
    if map_name is not None:
        eligible = eligible.loc[eligible.map_name == map_name]
    eligible = eligible.sort_values("match_start_time").tail(window)
    if eligible.empty:
        return {
            "avg_round_diff": 0.0,
            "avg_score_spread": 0.0,
            "dominating_rate": 0.0,
            "close_game_rate": 0.0,
            "score_volatility": 0.0,
            "round_diff_trend": 0.0,
            "sample_size": 0.0,
        }

    diffs = eligible.round_diff.astype(float).to_numpy()
    trend = float(np.polyfit(np.arange(len(diffs)), diffs, 1)[0]) if len(diffs) >= 2 else 0.0
    return {
        "avg_round_diff": float(diffs.mean()),
        "avg_score_spread": float(np.abs(diffs).mean()),
        "dominating_rate": float(eligible.dominant_win.mean()),
        "close_game_rate": float(eligible.close_game.mean()),
        "score_volatility": float(diffs.std(ddof=0)),
        "round_diff_trend": trend,
        "sample_size": float(len(eligible)),
    }


def build_score_matchup_features(
    maps: pd.DataFrame,
    team_a: str,
    team_b: str,
    map_name: str,
    as_of: str | pd.Timestamp,
    overall_window: int = 20,
    map_window: int = 15,
) -> dict[str, float]:
    """Build leakage-safe Team A minus Team B score features."""
    history = to_team_map_history(maps)
    a_recent = score_form_summary(history, team_a, as_of, window=overall_window)
    b_recent = score_form_summary(history, team_b, as_of, window=overall_window)
    a_map = score_form_summary(history, team_a, as_of, map_name, map_window)
    b_map = score_form_summary(history, team_b, as_of, map_name, map_window)

    return {
        "recent_round_diff": a_recent["avg_round_diff"] - b_recent["avg_round_diff"],
        "recent_score_spread_diff": a_recent["avg_score_spread"]
        - b_recent["avg_score_spread"],
        "recent_dominating_rate_diff": a_recent["dominating_rate"]
        - b_recent["dominating_rate"],
        "recent_close_game_rate_diff": a_recent["close_game_rate"]
        - b_recent["close_game_rate"],
        "score_volatility_diff": a_recent["score_volatility"]
        - b_recent["score_volatility"],
        "round_diff_trend_diff": a_recent["round_diff_trend"]
        - b_recent["round_diff_trend"],
        "map_round_diff": a_map["avg_round_diff"] - b_map["avg_round_diff"],
        "map_score_spread_diff": a_map["avg_score_spread"] - b_map["avg_score_spread"],
        "map_dominating_rate_diff": a_map["dominating_rate"] - b_map["dominating_rate"],
        "map_close_game_rate_diff": a_map["close_game_rate"] - b_map["close_game_rate"],
        "map_score_volatility_diff": a_map["score_volatility"]
        - b_map["score_volatility"],
        "recent_score_sample_size": min(a_recent["sample_size"], b_recent["sample_size"]),
        "map_score_sample_size": min(a_map["sample_size"], b_map["sample_size"]),
    }
