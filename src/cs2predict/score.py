from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import joblib
import numpy as np


@dataclass(frozen=True)
class ScorePrediction:
    expected_round_diff: float
    team_a_score: int
    team_b_score: int

    @property
    def label(self) -> str:
        return f"{self.team_a_score}-{self.team_b_score}"


def reference_score_from_margin(expected_round_diff: float) -> ScorePrediction:
    """Convert an expected MR12 margin into an interpretable score reference.

    This is a display summary, not a claim that the exact score is the most
    likely outcome. Overtime is intentionally left for a later count model.
    """
    margin = float(np.clip(expected_round_diff, -8.0, 8.0))
    losing_score = int(np.clip(round(13 - abs(margin)), 5, 12))
    if margin >= 0:
        a_score, b_score = 13, losing_score
    else:
        a_score, b_score = losing_score, 13
    return ScorePrediction(margin, a_score, b_score)


@dataclass
class PrototypeScoreModel:
    """Transparent round-difference baseline used before fitting real history."""

    margin_floor: float = -8.0
    margin_ceiling: float = 8.0

    def contribution_breakdown(self, f: Mapping[str, float]) -> dict[str, float]:
        return {
            "Team strength": 0.12 * f.get("elo_diff", 0.0) / 100.0
            + 0.08 * f.get("glicko_diff", 0.0) / 100.0,
            "Recent score spread": 0.20 * f.get("recent_round_diff", 0.0),
            "Map score spread": 0.70 * f.get("map_round_diff", 0.0),
            "Absolute spread profile": 0.10 * f.get("recent_score_spread_diff", 0.0)
            + 0.12 * f.get("map_score_spread_diff", 0.0),
            "Recent dominance": 2.00 * f.get("recent_dominating_rate_diff", 0.0),
            "Map dominance": 5.00 * f.get("map_dominating_rate_diff", 0.0),
            "Close-game profile": -0.80 * f.get("map_close_game_rate_diff", 0.0),
            "Score volatility": -0.18 * f.get("score_volatility_diff", 0.0)
            - 0.12 * f.get("map_score_volatility_diff", 0.0),
            "Score trend": 0.60 * f.get("round_diff_trend_diff", 0.0),
            "Roster quality": 5.00 * f.get("avg_rating_diff", 0.0)
            + 1.50 * f.get("top1_rating_diff", 0.0)
            + 0.80 * f.get("bottom_rating_diff", 0.0),
            "Map win-rate profile": 6.00 * f.get("map_winrate_diff", 0.0)
            + 0.50 * f.get("recent_map_winrate_diff", 0.0),
            "Side matchup": 5.00 * f.get("side_matchup_advantage", 0.0)
            + 0.60 * f.get("starting_side_modifier", 0.0),
        }

    def predict_round_diff(self, features: Mapping[str, float]) -> float:
        margin = sum(self.contribution_breakdown(features).values())
        return float(np.clip(margin, self.margin_floor, self.margin_ceiling))

    def predict_score(self, features: Mapping[str, float]) -> ScorePrediction:
        return reference_score_from_margin(self.predict_round_diff(features))


@dataclass
class FittedScoreModel:
    pipeline: object
    feature_names: list[str]

    def predict_round_diff(self, features: Mapping[str, float]) -> float:
        row = np.array([[float(features.get(name, 0.0)) for name in self.feature_names]])
        return float(self.pipeline.predict(row)[0])

    def predict_score(self, features: Mapping[str, float]) -> ScorePrediction:
        return reference_score_from_margin(self.predict_round_diff(features))

    @classmethod
    def load(cls, path: str | Path) -> "FittedScoreModel":
        payload = joblib.load(path)
        return cls(pipeline=payload["pipeline"], feature_names=payload["feature_names"])
