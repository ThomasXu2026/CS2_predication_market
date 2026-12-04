import math

import pandas as pd
import pytest

from src.cs2predict.series import pre_veto_series_probability, score_distribution, series_win_probability


def test_bo1_equals_map_probability():
    assert series_win_probability([0.63], 1) == pytest.approx(0.63)


def test_bo3_matches_closed_form():
    p1, p2, p3 = 0.60, 0.45, 0.55
    expected = p1 * p2 + p1 * (1 - p2) * p3 + (1 - p1) * p2 * p3
    assert series_win_probability([p1, p2, p3], 3) == pytest.approx(expected)


def test_fair_maps_give_fair_series():
    assert series_win_probability([0.5] * 5, 5) == pytest.approx(0.5)


def test_score_distribution_sums_to_one():
    distribution = score_distribution([0.60, 0.45, 0.55], 3)
    assert sum(distribution.values()) == pytest.approx(1.0)
    assert set(distribution) == {"2-0", "2-1", "0-2", "1-2"}


def test_pre_veto_is_reproducible():
    pool = pd.DataFrame(
        {
            "map_name": ["A", "B", "C"],
            "team_a_probability": [0.6, 0.5, 0.4],
            "team_a_pick_rate": [0.3, 0.3, 0.3],
            "team_b_pick_rate": [0.3, 0.3, 0.3],
            "team_a_ban_rate": [0.1, 0.1, 0.1],
            "team_b_ban_rate": [0.1, 0.1, 0.1],
        }
    )
    first, _ = pre_veto_series_probability(pool, 3, simulations=250, seed=9)
    second, _ = pre_veto_series_probability(pool, 3, simulations=250, seed=9)
    assert first == second
    assert math.isclose(first, 0.5, abs_tol=0.04)

