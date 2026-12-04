from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


CS2_RELEASE_DATE = pd.Timestamp("2023-09-27")
SUPPORTED_TIERS = frozenset({"S", "A"})


def _require_columns(frame: pd.DataFrame, required: set[str], table: str) -> None:
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{table} is missing columns: {sorted(missing)}")


def filter_cs2_tier_events(events: pd.DataFrame) -> pd.DataFrame:
    """Keep CS2 S/A-tier events beginning on or after the public CS2 release."""
    _require_columns(
        events,
        {"event_id", "event_name", "tier", "start_date", "end_date", "game"},
        "events",
    )
    scoped = events.copy()
    scoped["start_date"] = pd.to_datetime(scoped.start_date, errors="raise").dt.tz_localize(None)
    scoped["end_date"] = pd.to_datetime(scoped.end_date, errors="raise").dt.tz_localize(None)
    scoped["tier"] = scoped.tier.astype(str).str.strip().str.upper().str.replace("-TIER", "", regex=False)
    scoped["game"] = scoped.game.astype(str).str.strip().str.upper()
    mask = (
        scoped.tier.isin(SUPPORTED_TIERS)
        & scoped.game.isin({"CS2", "COUNTER-STRIKE 2"})
        & (scoped.start_date >= CS2_RELEASE_DATE)
    )
    return scoped.loc[mask].sort_values(["start_date", "event_name"]).reset_index(drop=True)


@dataclass(frozen=True)
class ScopedHistory:
    events: pd.DataFrame
    matches: pd.DataFrame
    maps: pd.DataFrame


def scope_history(
    events: pd.DataFrame, matches: pd.DataFrame, maps: pd.DataFrame
) -> ScopedHistory:
    """Filter normalized history to completed maps from eligible CS2 S/A events."""
    scoped_events = filter_cs2_tier_events(events)
    _require_columns(
        matches,
        {"match_id", "event_id", "start_time", "team_a", "team_b", "best_of", "series_winner"},
        "matches",
    )
    _require_columns(
        maps,
        {"match_id", "map_number", "map_name", "team_a_score", "team_b_score", "map_winner"},
        "maps",
    )

    scoped_matches = matches.copy()
    scoped_matches["start_time"] = pd.to_datetime(
        scoped_matches.start_time, errors="raise"
    ).dt.tz_localize(None)
    scoped_matches = scoped_matches.loc[
        scoped_matches.event_id.isin(scoped_events.event_id)
        & (scoped_matches.start_time >= CS2_RELEASE_DATE)
        & scoped_matches.series_winner.notna()
    ].copy()
    scoped_maps = maps.loc[
        maps.match_id.isin(scoped_matches.match_id) & maps.map_winner.notna()
    ].copy()
    matches_with_maps = set(scoped_maps.match_id)
    scoped_matches = scoped_matches.loc[scoped_matches.match_id.isin(matches_with_maps)].copy()

    return ScopedHistory(
        events=scoped_events.reset_index(drop=True),
        matches=scoped_matches.sort_values("start_time").reset_index(drop=True),
        maps=scoped_maps.sort_values(["match_id", "map_number"]).reset_index(drop=True),
    )


def coverage_report(history: ScopedHistory) -> dict[str, object]:
    if history.events.empty:
        return {
            "complete_enough_to_model": False,
            "event_count": 0,
            "match_count": 0,
            "map_count": 0,
            "team_count": 0,
            "tiers": [],
            "first_match": None,
            "last_match": None,
        }
    teams = set(history.matches.team_a).union(history.matches.team_b)
    first_match = history.matches.start_time.min() if not history.matches.empty else None
    last_match = history.matches.start_time.max() if not history.matches.empty else None
    return {
        "complete_enough_to_model": bool(
            not history.matches.empty
            and not history.maps.empty
            and set(history.events.tier.unique()) == SUPPORTED_TIERS
        ),
        "event_count": int(len(history.events)),
        "match_count": int(len(history.matches)),
        "map_count": int(len(history.maps)),
        "team_count": int(len(teams)),
        "tiers": sorted(history.events.tier.unique().tolist()),
        "first_match": first_match.isoformat() if first_match is not None else None,
        "last_match": last_match.isoformat() if last_match is not None else None,
    }
