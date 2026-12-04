import pandas as pd

from src.cs2predict.scope import coverage_report, filter_cs2_tier_events, scope_history


def sample_tables():
    events = pd.DataFrame(
        [
            ["e1", "Old CS:GO", "S", "2023-09-01", "2023-09-10", "CSGO"],
            ["e2", "CS2 S Event", "S", "2023-10-01", "2023-10-08", "CS2"],
            ["e3", "CS2 A Event", "A-Tier", "2024-02-01", "2024-02-05", "Counter-Strike 2"],
            ["e4", "CS2 B Event", "B", "2024-03-01", "2024-03-05", "CS2"],
        ],
        columns=["event_id", "event_name", "tier", "start_date", "end_date", "game"],
    )
    matches = pd.DataFrame(
        [
            ["m1", "e2", "2023-10-02", "A", "B", 3, "A"],
            ["m2", "e3", "2024-02-02", "C", "D", 1, "D"],
            ["m3", "e4", "2024-03-02", "E", "F", 3, "E"],
        ],
        columns=["match_id", "event_id", "start_time", "team_a", "team_b", "best_of", "series_winner"],
    )
    maps = pd.DataFrame(
        [
            ["m1", 1, "Dust2", 13, 8, "A"],
            ["m2", 1, "Nuke", 10, 13, "D"],
            ["m3", 1, "Mirage", 13, 11, "E"],
        ],
        columns=["match_id", "map_number", "map_name", "team_a_score", "team_b_score", "map_winner"],
    )
    return events, matches, maps


def test_only_cs2_s_and_a_events_remain():
    events, _, _ = sample_tables()
    scoped = filter_cs2_tier_events(events)
    assert scoped.event_id.tolist() == ["e2", "e3"]
    assert scoped.tier.tolist() == ["S", "A"]


def test_history_and_coverage_are_synchronized():
    history = scope_history(*sample_tables())
    assert history.matches.match_id.tolist() == ["m1", "m2"]
    assert history.maps.match_id.tolist() == ["m1", "m2"]
    report = coverage_report(history)
    assert report["event_count"] == 2
    assert report["match_count"] == 2
    assert report["map_count"] == 2
    assert report["team_count"] == 4
    assert report["complete_enough_to_model"] is True
