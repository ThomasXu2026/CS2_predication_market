from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import joblib
import numpy as np


FEATURE_NAMES = [
    "elo_diff",
    "glicko_diff",
    "glicko_rd_diff",
    "recent_10_map_winrate_diff",
    "weighted_map_winrate_diff",
    "recent_round_diff",
    "recent_score_spread_diff",
    "recent_dominating_rate_diff",
    "recent_close_game_rate_diff",
    "score_volatility_diff",
    "round_diff_trend_diff",
    "roster_age_days_diff",
    "maps_together_diff",
    "roster_continuity_diff",
    "avg_rating_diff",
    "top1_rating_diff",
    "top2_avg_rating_diff",
    "bottom_rating_diff",
    "rating_std_diff",
    "star_dependency_diff",
    "avg_adr_diff",
    "avg_kast_diff",
    "avg_kpr_diff",
    "avg_dpr_diff",
    "map_winrate_diff",
    "recent_map_winrate_diff",
    "pick_rate_diff",
    "ban_rate_diff",
    "map_round_diff",
    "map_score_spread_diff",
    "map_dominating_rate_diff",
    "map_close_game_rate_diff",
    "map_score_volatility_diff",
    "map_experience_diff",
    "side_matchup_advantage",
    "starting_side_modifier",
]


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-value)
        return 1.0 / (1.0 + z)
    z = math.exp(value)
    return z / (1.0 + z)


@dataclass
class PrototypeMapModel:
    """Transparent, hand-weighted MVP; it is not a fitted historical model."""

    probability_floor: float = 0.08
    probability_ceiling: float = 0.92

    def score_contributions(self, f: Mapping[str, float]) -> dict[str, float]:
        # Scales put unlike inputs on comparable ranges before weighting.
        contributions = {
            "Elo": 0.15 * f.get("elo_diff", 0.0) / 200.0,
            "Glicko": 0.10 * f.get("glicko_diff", 0.0) / 200.0,
            # Higher RD is more uncertainty, not strength, so only penalize a large imbalance.
            "Rating uncertainty": -0.08 * f.get("glicko_rd_diff", 0.0) / 50.0,
            "Recent overall form": 0.25 * f.get("recent_10_map_winrate_diff", 0.0),
            "Time-weighted form": 0.20 * f.get("weighted_map_winrate_diff", 0.0),
            "Recent round difference": 0.04 * f.get("recent_round_diff", 0.0),
            "Recent dominance": 0.30 * f.get("recent_dominating_rate_diff", 0.0),
            "Score trend": 0.10 * f.get("round_diff_trend_diff", 0.0),
            # Volatility is not automatically good or bad; in the prototype,
            # greater Team A volatility receives a small stability penalty.
            "Score stability": -0.025 * f.get("score_volatility_diff", 0.0),
            "Roster rating": 2.30 * f.get("avg_rating_diff", 0.0),
            "Star strength": 0.70 * f.get("top1_rating_diff", 0.0),
            "Roster floor": 0.55 * f.get("bottom_rating_diff", 0.0),
            "Roster balance": -0.35 * f.get("rating_std_diff", 0.0),
            "Star dependency": -0.20 * f.get("star_dependency_diff", 0.0),
            "ADR": 0.025 * f.get("avg_adr_diff", 0.0),
            "KAST": 1.10 * f.get("avg_kast_diff", 0.0),
            "KPR/DPR": 1.10
            * (f.get("avg_kpr_diff", 0.0) - f.get("avg_dpr_diff", 0.0)),
            "Roster stability": 0.35 * f.get("roster_continuity_diff", 0.0)
            + 0.0005 * f.get("roster_age_days_diff", 0.0)
            + 0.003 * f.get("maps_together_diff", 0.0),
            "Historical map win rate": 3.00 * f.get("map_winrate_diff", 0.0),
            "Recent map form": 0.30 * f.get("recent_map_winrate_diff", 0.0),
            "Map round difference": 0.07 * f.get("map_round_diff", 0.0),
            "Map dominance": 0.45 * f.get("map_dominating_rate_diff", 0.0),
            "Map close-game profile": -0.10 * f.get("map_close_game_rate_diff", 0.0),
            "Map score stability": -0.025 * f.get("map_score_volatility_diff", 0.0),
            "Map experience": 0.002 * f.get("map_experience_diff", 0.0),
            "Map preference": 0.20
            * (f.get("pick_rate_diff", 0.0) - f.get("ban_rate_diff", 0.0)),
            "T/CT matchup": 4.00 * f.get("side_matchup_advantage", 0.0),
            # Small by design: the other team gets the same number of regulation-half starts.
            "Starting side": 0.35 * f.get("starting_side_modifier", 0.0),
        }
        return contributions

    def predict_probability(self, features: Mapping[str, float]) -> float:
        score = sum(self.score_contributions(features).values())
        probability = _sigmoid(score)
        return float(np.clip(probability, self.probability_floor, self.probability_ceiling))


@dataclass
class FittedMapModel:
    pipeline: object
    feature_names: list[str]

    def predict_probability(self, features: Mapping[str, float]) -> float:
        row = np.array([[float(features.get(name, 0.0)) for name in self.feature_names]])
        return float(self.pipeline.predict_proba(row)[0, 1])

    @classmethod
    def load(cls, path: str | Path) -> "FittedMapModel":
        payload = joblib.load(path)
        return cls(pipeline=payload["pipeline"], feature_names=payload["feature_names"])
