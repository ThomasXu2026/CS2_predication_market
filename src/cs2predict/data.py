from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class DataBundle:
    teams: pd.DataFrame
    maps: pd.DataFrame
    rosters: pd.DataFrame


def _add_demo_score_features(
    teams: pd.DataFrame, maps: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Backfill transparent score-form proxies for the bundled demo only.

    Production modeling tables should calculate these columns from historical
    map scores with strict pre-match cutoffs. The proxies keep the dashboard
    runnable before a real S/A-tier history is connected.
    """
    teams = teams.copy()
    maps = maps.copy()
    if "recent_dominating_rate" not in teams:
        teams["recent_dominating_rate"] = (
            0.12
            + 0.55 * (teams["recent_10_map_winrate"] - 0.5)
            + 0.035 * teams["recent_round_diff"].clip(lower=0)
        ).clip(0.05, 0.65)
    if "recent_score_spread" not in teams:
        teams["recent_score_spread"] = 2.4 + teams["recent_round_diff"].abs()
    if "recent_close_game_rate" not in teams:
        teams["recent_close_game_rate"] = (
            0.42 - 0.035 * teams["recent_round_diff"].abs()
        ).clip(0.18, 0.50)
    if "score_volatility" not in teams:
        teams["score_volatility"] = (
            3.7 - 0.35 * teams["roster_continuity"] + 0.006 * teams["glicko_rd"]
        ).clip(2.5, 5.0)
    if "round_diff_trend" not in teams:
        teams["round_diff_trend"] = (
            teams["weighted_map_winrate"] - teams["recent_10_map_winrate"]
        ) * 10.0

    if "map_dominating_rate" not in maps:
        maps["map_dominating_rate"] = (
            0.14
            + 0.50 * (maps["map_winrate"] - 0.5)
            + 0.035 * maps["map_round_diff"].clip(lower=0)
        ).clip(0.04, 0.70)
    if "map_score_spread" not in maps:
        maps["map_score_spread"] = 2.2 + maps["map_round_diff"].abs()
    if "map_close_game_rate" not in maps:
        maps["map_close_game_rate"] = (
            0.43 - 0.03 * maps["map_round_diff"].abs()
        ).clip(0.16, 0.50)
    if "map_score_volatility" not in maps:
        maps["map_score_volatility"] = (
            3.8 - 0.12 * maps["map_round_diff"].abs()
        ).clip(2.4, 4.5)
    return teams, maps


def _require_columns(frame: pd.DataFrame, required: set[str], name: str) -> None:
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing columns: {sorted(missing)}")


def load_data(data_dir: str | Path) -> DataBundle:
    data_dir = Path(data_dir)
    teams = pd.read_csv(data_dir / "demo_team_profiles.csv")
    maps = pd.read_csv(data_dir / "demo_map_profiles.csv")
    rosters = pd.read_csv(data_dir / "demo_rosters.csv")
    teams, maps = _add_demo_score_features(teams, maps)

    _require_columns(
        teams,
        {
            "team",
            "elo",
            "glicko",
            "glicko_rd",
            "recent_10_map_winrate",
            "weighted_map_winrate",
            "recent_round_diff",
            "roster_age_days",
            "maps_together",
            "roster_continuity",
            "recent_dominating_rate",
            "recent_score_spread",
            "recent_close_game_rate",
            "score_volatility",
            "round_diff_trend",
        },
        "team profiles",
    )
    _require_columns(
        maps,
        {
            "team",
            "map_name",
            "map_winrate",
            "recent_map_winrate",
            "map_round_diff",
            "map_experience",
            "t_round_winrate",
            "ct_round_winrate",
            "pick_rate",
            "ban_rate",
            "map_dominating_rate",
            "map_score_spread",
            "map_close_game_rate",
            "map_score_volatility",
        },
        "map profiles",
    )
    _require_columns(
        rosters,
        {"team", "player", "rating", "adr", "kast", "kpr", "dpr"},
        "rosters",
    )

    for frame in (teams, maps, rosters):
        if frame.isna().any().any():
            raise ValueError("Demo input contains missing values.")
    if teams["team"].duplicated().any():
        raise ValueError("Each team must appear once in team profiles.")
    if maps[["team", "map_name"]].duplicated().any():
        raise ValueError("Each team/map pair must appear once in map profiles.")
    if rosters["player"].duplicated().any():
        duplicates = sorted(rosters.loc[rosters.player.duplicated(False), "player"].unique())
        raise ValueError(
            "Player handles must be unique in the prediction pool; use stable player IDs "
            f"when handles collide. Duplicates: {duplicates}"
        )
    return DataBundle(teams=teams, maps=maps, rosters=rosters)


def available_maps(bundle: DataBundle, team_a: str, team_b: str) -> list[str]:
    a = set(bundle.maps.loc[bundle.maps.team == team_a, "map_name"])
    b = set(bundle.maps.loc[bundle.maps.team == team_b, "map_name"])
    return sorted(a.intersection(b))
