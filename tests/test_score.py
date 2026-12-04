from pathlib import Path

import pandas as pd
import pytest

from src.cs2predict.data import load_data
from src.cs2predict.features import build_map_features
from src.cs2predict.score import PrototypeScoreModel, reference_score_from_margin
from src.cs2predict.score_features import (
    build_score_matchup_features,
    score_form_summary,
    to_team_map_history,
)


DATA = Path(__file__).resolve().parents[1] / "data"


def sample_map_history():
    return pd.DataFrame(
        [
            ["m1", "2026-01-01", "Dust2", "A", "B", 13, 7],
            ["m2", "2026-01-05", "Dust2", "A", "C", 13, 11],
            ["m3", "2026-01-10", "Dust2", "B", "C", 13, 9],
            # This target-date row must not enter features calculated as of the same timestamp.
            ["m4", "2026-01-15", "Dust2", "A", "B", 0, 13],
        ],
        columns=[
            "match_id",
            "match_start_time",
            "map_name",
            "team_a",
            "team_b",
            "team_a_score",
            "team_b_score",
        ],
    )


def test_reference_score_preserves_margin_direction():
    positive = reference_score_from_margin(3.2)
    negative = reference_score_from_margin(-2.1)
    assert positive.label == "13-10"
    assert negative.label == "11-13"


def test_score_features_use_strict_pre_match_cutoff():
    history = to_team_map_history(sample_map_history())
    summary = score_form_summary(history, "A", "2026-01-15", "Dust2")
    assert summary["sample_size"] == 2
    assert summary["avg_round_diff"] == pytest.approx(4.0)
    assert summary["dominating_rate"] == pytest.approx(0.5)
    assert summary["close_game_rate"] == pytest.approx(0.5)


def test_matchup_score_features_are_team_a_minus_team_b():
    features = build_score_matchup_features(
        sample_map_history(), "A", "B", "Dust2", "2026-01-15"
    )
    assert features["recent_round_diff"] > 0
    assert features["map_dominating_rate_diff"] > 0
    assert features["map_score_sample_size"] == 2


def test_prototype_score_model_returns_interpretable_prediction():
    bundle = load_data(DATA)
    features = build_map_features(bundle, "Vitality", "Team Spirit", "Dust2", "T")
    prediction = PrototypeScoreModel().predict_score(features)
    assert -8 <= prediction.expected_round_diff <= 8
    assert 5 <= prediction.team_a_score <= 13
    assert 5 <= prediction.team_b_score <= 13
    assert max(prediction.team_a_score, prediction.team_b_score) == 13
