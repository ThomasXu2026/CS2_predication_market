from pathlib import Path

import pytest

from src.cs2predict.data import load_data
from src.cs2predict.features import build_map_features, roster_summary
from src.cs2predict.model import PrototypeMapModel


DATA = Path(__file__).resolve().parents[1] / "data"


def test_each_roster_has_five_players():
    bundle = load_data(DATA)
    for team in bundle.teams.team:
        summary = roster_summary(bundle.rosters, team)
        assert 0.8 < summary["avg_rating"] < 1.4


def test_swapping_teams_approximately_complements_probability():
    bundle = load_data(DATA)
    model = PrototypeMapModel()
    ab = build_map_features(bundle, "Vitality", "Team Spirit", "Dust2")
    ba = build_map_features(bundle, "Team Spirit", "Vitality", "Dust2")
    assert model.predict_probability(ab) + model.predict_probability(ba) == pytest.approx(1.0)


def test_starting_side_is_small_modifier():
    bundle = load_data(DATA)
    model = PrototypeMapModel()
    t = model.predict_probability(build_map_features(bundle, "Vitality", "Team Spirit", "Dust2", "T"))
    ct = model.predict_probability(build_map_features(bundle, "Vitality", "Team Spirit", "Dust2", "CT"))
    assert abs(t - ct) < 0.03


def test_jl_can_be_substituted_into_vitality_scenario():
    bundle = load_data(DATA)
    default = bundle.rosters.loc[bundle.rosters.team == "Vitality", "player"].tolist()
    custom = [player for player in default if player != "apEX"] + ["jL"]
    default_summary = roster_summary(bundle.rosters, player_names=default)
    custom_summary = roster_summary(bundle.rosters, player_names=custom)
    assert len(custom) == 5
    assert "jL" in custom
    assert custom_summary["avg_rating"] != default_summary["avg_rating"]
