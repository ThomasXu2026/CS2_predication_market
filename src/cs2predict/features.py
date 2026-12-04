from __future__ import annotations

import numpy as np
import pandas as pd

from .data import DataBundle


def _rate(value: float) -> float:
    """Accept either 0-1 proportions or 0-100 percentages."""
    value = float(value)
    return value / 100.0 if abs(value) > 1.0 else value


def roster_summary(
    rosters: pd.DataFrame,
    team: str | None = None,
    player_names: list[str] | tuple[str, ...] | None = None,
) -> dict[str, float]:
    if player_names is not None:
        if len(player_names) != 5 or len(set(player_names)) != 5:
            raise ValueError("A prediction roster must contain five different players.")
        rows = rosters.loc[rosters.player.isin(player_names)].copy()
        found = set(rows.player)
        missing = set(player_names).difference(found)
        if missing:
            raise ValueError(f"Player profiles not found: {sorted(missing)}")
    elif team is not None:
        rows = rosters.loc[rosters.team == team].copy()
    else:
        raise ValueError("Provide either team or player_names.")
    if len(rows) != 5:
        label = team if team is not None else "Selected roster"
        raise ValueError(f"{label} must have exactly five current players; found {len(rows)}")
    ratings = rows.rating.astype(float).sort_values(ascending=False).to_numpy()
    return {
        "avg_rating": float(ratings.mean()),
        "top1_rating": float(ratings[0]),
        "top2_avg_rating": float(ratings[:2].mean()),
        "bottom_rating": float(ratings[-1]),
        "rating_std": float(ratings.std(ddof=0)),
        "star_dependency": float(ratings[0] - ratings[1:].mean()),
        "avg_adr": float(rows.adr.mean()),
        "avg_kast": _rate(float(rows.kast.mean())),
        "avg_kpr": float(rows.kpr.mean()),
        "avg_dpr": float(rows.dpr.mean()),
    }


def _single_row(frame: pd.DataFrame, **filters: str) -> pd.Series:
    mask = pd.Series(True, index=frame.index)
    for column, value in filters.items():
        mask &= frame[column] == value
    rows = frame.loc[mask]
    if len(rows) != 1:
        raise ValueError(f"Expected one row for {filters}, found {len(rows)}")
    return rows.iloc[0]


def build_map_features(
    bundle: DataBundle,
    team_a: str,
    team_b: str,
    map_name: str,
    starting_side: str = "Unknown",
    roster_a: list[str] | tuple[str, ...] | None = None,
    roster_b: list[str] | tuple[str, ...] | None = None,
) -> dict[str, float]:
    """Build symmetric Team A minus Team B pre-match features."""
    if team_a == team_b:
        raise ValueError("Team A and Team B must be different.")

    a_team = _single_row(bundle.teams, team=team_a)
    b_team = _single_row(bundle.teams, team=team_b)
    a_map = _single_row(bundle.maps, team=team_a, map_name=map_name)
    b_map = _single_row(bundle.maps, team=team_b, map_name=map_name)
    a_roster = roster_summary(bundle.rosters, team_a, roster_a)
    b_roster = roster_summary(bundle.rosters, team_b, roster_b)

    features: dict[str, float] = {}
    for name in ("elo", "glicko", "glicko_rd", "roster_age_days", "maps_together"):
        features[f"{name}_diff"] = float(a_team[name] - b_team[name])
    features["recent_round_diff"] = float(
        a_team["recent_round_diff"] - b_team["recent_round_diff"]
    )
    features["recent_score_spread_diff"] = float(
        a_team["recent_score_spread"] - b_team["recent_score_spread"]
    )
    for name in (
        "recent_10_map_winrate",
        "weighted_map_winrate",
        "roster_continuity",
        "recent_dominating_rate",
        "recent_close_game_rate",
    ):
        features[f"{name}_diff"] = _rate(a_team[name]) - _rate(b_team[name])
    features["score_volatility_diff"] = float(
        a_team["score_volatility"] - b_team["score_volatility"]
    )
    features["round_diff_trend_diff"] = float(
        a_team["round_diff_trend"] - b_team["round_diff_trend"]
    )
    for name in a_roster:
        features[f"{name}_diff"] = a_roster[name] - b_roster[name]

    for name in (
        "map_winrate",
        "recent_map_winrate",
        "pick_rate",
        "ban_rate",
    ):
        features[f"{name}_diff"] = _rate(a_map[name]) - _rate(b_map[name])
    features["map_round_diff"] = float(a_map["map_round_diff"] - b_map["map_round_diff"])
    features["map_score_spread_diff"] = float(
        a_map["map_score_spread"] - b_map["map_score_spread"]
    )
    for name in ("map_dominating_rate", "map_close_game_rate"):
        features[f"{name}_diff"] = _rate(a_map[name]) - _rate(b_map[name])
    features["map_score_volatility_diff"] = float(
        a_map["map_score_volatility"] - b_map["map_score_volatility"]
    )
    features["map_experience_diff"] = float(
        a_map["map_experience"] - b_map["map_experience"]
    )

    a_t = _rate(a_map.t_round_winrate)
    a_ct = _rate(a_map.ct_round_winrate)
    b_t = _rate(b_map.t_round_winrate)
    b_ct = _rate(b_map.ct_round_winrate)
    # Opponent-adjusted probability that Team A wins a round on each side.
    a_as_t = (a_t + (1.0 - b_ct)) / 2.0
    a_as_ct = (a_ct + (1.0 - b_t)) / 2.0
    features["a_as_t_round_probability"] = a_as_t
    features["a_as_ct_round_probability"] = a_as_ct
    features["side_matchup_advantage"] = ((a_as_t + a_as_ct) / 2.0) - 0.5

    side = starting_side.strip().upper()
    if side == "T":
        features["starting_side_modifier"] = a_as_t - a_as_ct
    elif side == "CT":
        features["starting_side_modifier"] = a_as_ct - a_as_t
    elif side == "UNKNOWN":
        features["starting_side_modifier"] = 0.0
    else:
        raise ValueError("starting_side must be T, CT, or Unknown")
    return features


def map_pool_table(
    bundle: DataBundle,
    team_a: str,
    team_b: str,
    model: object,
    roster_a: list[str] | tuple[str, ...] | None = None,
    roster_b: list[str] | tuple[str, ...] | None = None,
    score_model: object | None = None,
) -> pd.DataFrame:
    from .data import available_maps

    rows = []
    for map_name in available_maps(bundle, team_a, team_b):
        features = build_map_features(
            bundle, team_a, team_b, map_name, roster_a=roster_a, roster_b=roster_b
        )
        probability = float(model.predict_probability(features))
        a_map = _single_row(bundle.maps, team=team_a, map_name=map_name)
        b_map = _single_row(bundle.maps, team=team_b, map_name=map_name)
        row = {
                "map_name": map_name,
                "team_a_probability": probability,
                "team_b_probability": 1.0 - probability,
                "team_a_pick_rate": _rate(a_map.pick_rate),
                "team_b_pick_rate": _rate(b_map.pick_rate),
                "team_a_ban_rate": _rate(a_map.ban_rate),
                "team_b_ban_rate": _rate(b_map.ban_rate),
            }
        if score_model is not None:
            score_prediction = score_model.predict_score(features)
            row["expected_round_diff"] = score_prediction.expected_round_diff
            row["reference_score"] = score_prediction.label
        rows.append(row)
    return pd.DataFrame(rows).sort_values("team_a_probability", ascending=False)
