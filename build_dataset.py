from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from src.cs2predict.scope import coverage_report, scope_history


MATCH_LINKED_TABLES = {
    "rosters.csv",
    "player_match_stats.csv",
    "player_map_stats.csv",
    "vetoes.csv",
}


def _read_required(source: Path, filename: str) -> pd.DataFrame:
    path = source / filename
    if not path.exists():
        raise FileNotFoundError(f"Required input not found: {path}")
    return pd.read_csv(path)


def build_dataset(source_dir: str | Path, output_dir: str | Path) -> dict[str, object]:
    source = Path(source_dir)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    history = scope_history(
        _read_required(source, "events.csv"),
        _read_required(source, "matches.csv"),
        _read_required(source, "maps.csv"),
    )
    history.events.to_csv(output / "events.csv", index=False)
    history.matches.to_csv(output / "matches.csv", index=False)
    history.maps.to_csv(output / "maps.csv", index=False)

    valid_match_ids = set(history.matches.match_id)
    for filename in MATCH_LINKED_TABLES:
        path = source / filename
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        if "match_id" not in frame:
            raise ValueError(f"{filename} must contain match_id")
        frame.loc[frame.match_id.isin(valid_match_ids)].to_csv(output / filename, index=False)

    rankings_path = source / "team_rankings.csv"
    if rankings_path.exists():
        rankings = pd.read_csv(rankings_path)
        if "timestamp" not in rankings:
            raise ValueError("team_rankings.csv must contain timestamp")
        rankings["timestamp"] = pd.to_datetime(rankings.timestamp, errors="raise")
        rankings.loc[
            rankings.timestamp >= pd.Timestamp("2023-09-27")
        ].to_csv(output / "team_rankings.csv", index=False)

    report = coverage_report(history)
    (output / "scope_metadata.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python build_dataset.py RAW_DATA_DIR OUTPUT_DIR")
    print(json.dumps(build_dataset(sys.argv[1], sys.argv[2]), indent=2))
