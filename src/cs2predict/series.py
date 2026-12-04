from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import numpy as np
import pandas as pd


def series_win_probability(map_probabilities: Sequence[float], best_of: int) -> float:
    """Exact Team A win probability for an ordered best-of map sequence."""
    if best_of not in {1, 3, 5}:
        raise ValueError("best_of must be 1, 3, or 5")
    if len(map_probabilities) != best_of:
        raise ValueError(f"BO{best_of} requires exactly {best_of} ordered map probabilities")
    probabilities = tuple(float(p) for p in map_probabilities)
    if any(p < 0.0 or p > 1.0 for p in probabilities):
        raise ValueError("Map probabilities must be between 0 and 1")
    wins_needed = best_of // 2 + 1

    @lru_cache(maxsize=None)
    def recurse(a_wins: int, b_wins: int, map_index: int) -> float:
        if a_wins == wins_needed:
            return 1.0
        if b_wins == wins_needed:
            return 0.0
        p = probabilities[map_index]
        return p * recurse(a_wins + 1, b_wins, map_index + 1) + (1.0 - p) * recurse(
            a_wins, b_wins + 1, map_index + 1
        )

    return recurse(0, 0, 0)


def _appearance_weights(pool: pd.DataFrame) -> np.ndarray:
    survival = (1.0 - pool.team_a_ban_rate) * (1.0 - pool.team_b_ban_rate)
    preference = 0.20 + pool.team_a_pick_rate + pool.team_b_pick_rate
    weights = np.asarray(survival * preference, dtype=float)
    if not np.isfinite(weights).all() or weights.sum() <= 0:
        return np.ones(len(pool), dtype=float) / len(pool)
    return weights / weights.sum()


def pre_veto_series_probability(
    map_pool: pd.DataFrame,
    best_of: int,
    simulations: int = 5000,
    seed: int = 703,
) -> tuple[float, pd.DataFrame]:
    """Approximate pre-veto probability by weighted map-order simulation."""
    if best_of not in {1, 3, 5}:
        raise ValueError("best_of must be 1, 3, or 5")
    if len(map_pool) < best_of:
        raise ValueError(f"Need at least {best_of} maps in the shared pool")
    required = {
        "map_name",
        "team_a_probability",
        "team_a_pick_rate",
        "team_b_pick_rate",
        "team_a_ban_rate",
        "team_b_ban_rate",
    }
    missing = required.difference(map_pool.columns)
    if missing:
        raise ValueError(f"Map pool is missing columns: {sorted(missing)}")

    rng = np.random.default_rng(seed)
    weights = _appearance_weights(map_pool)
    outcomes: list[float] = []
    scenario_counts: dict[tuple[str, ...], int] = {}
    for _ in range(simulations):
        indexes = rng.choice(len(map_pool), size=best_of, replace=False, p=weights)
        chosen = map_pool.iloc[indexes]
        scenario = tuple(chosen.map_name.tolist())
        scenario_counts[scenario] = scenario_counts.get(scenario, 0) + 1
        outcomes.append(series_win_probability(chosen.team_a_probability.tolist(), best_of))

    scenarios = pd.DataFrame(
        [
            {
                "ordered_maps": " → ".join(maps),
                "simulation_share": count / simulations,
            }
            for maps, count in scenario_counts.items()
        ]
    ).sort_values("simulation_share", ascending=False)
    return float(np.mean(outcomes)), scenarios.head(10).reset_index(drop=True)


def score_distribution(map_probabilities: Sequence[float], best_of: int) -> dict[str, float]:
    """Return exact terminal score probabilities using forward state propagation."""
    if len(map_probabilities) != best_of:
        raise ValueError(f"BO{best_of} requires {best_of} probabilities")
    wins_needed = best_of // 2 + 1
    states: dict[tuple[int, int], float] = {(0, 0): 1.0}
    terminal: dict[str, float] = {}
    for probability in map_probabilities:
        next_states: dict[tuple[int, int], float] = {}
        for (a_wins, b_wins), mass in states.items():
            for winner_a, branch in ((True, probability), (False, 1.0 - probability)):
                new_a = a_wins + int(winner_a)
                new_b = b_wins + int(not winner_a)
                if new_a == wins_needed or new_b == wins_needed:
                    label = f"{new_a}-{new_b}"
                    terminal[label] = terminal.get(label, 0.0) + mass * branch
                else:
                    state = (new_a, new_b)
                    next_states[state] = next_states.get(state, 0.0) + mass * branch
        states = next_states
        if not states:
            break
    return terminal

