from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.cs2predict.evaluation import (
    prediction_consistency,
    probability_metrics,
    regression_metrics,
)
from src.cs2predict.model import FEATURE_NAMES

try:
    from sklearn.frozen import FrozenEstimator
except ImportError:  # scikit-learn before FrozenEstimator was introduced
    FrozenEstimator = None


def chronological_slices(size: int) -> tuple[slice, slice, slice]:
    train_end = int(size * 0.70)
    validation_end = int(size * 0.85)
    if train_end < 30 or validation_end == train_end or validation_end == size:
        raise ValueError("Use at least 45 chronological map rows for a meaningful split.")
    return slice(0, train_end), slice(train_end, validation_end), slice(validation_end, size)


def main(input_csv: str, output_dir: str) -> None:
    frame = pd.read_csv(input_csv, parse_dates=["match_start_time"]).sort_values(
        "match_start_time"
    )
    feature_names = [name for name in FEATURE_NAMES if name in frame.columns]
    if not feature_names:
        raise ValueError("No recognized model features were found.")
    if "team_a_win" not in frame:
        raise ValueError("Training data must contain team_a_win.")

    train_slice, validation_slice, test_slice = chronological_slices(len(frame))
    x = frame[feature_names]
    y = frame.team_a_win.astype(int)
    base_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=2000, C=0.5)),
        ]
    )
    base_pipeline.fit(x.iloc[train_slice], y.iloc[train_slice])
    # Calibrate only with later validation rows, preserving time order.
    if FrozenEstimator is not None:
        calibrated = CalibratedClassifierCV(FrozenEstimator(base_pipeline), method="sigmoid")
    else:
        calibrated = CalibratedClassifierCV(base_pipeline, cv="prefit", method="sigmoid")
    calibrated.fit(x.iloc[validation_slice], y.iloc[validation_slice])
    probabilities = calibrated.predict_proba(x.iloc[test_slice])[:, 1]
    metrics: dict[str, object] = {
        "win_model": probability_metrics(y.iloc[test_slice].to_numpy(), probabilities)
    }
    metrics["split"] = {
        "train_rows": len(x.iloc[train_slice]),
        "validation_rows": len(x.iloc[validation_slice]),
        "test_rows": len(x.iloc[test_slice]),
    }

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"pipeline": calibrated, "feature_names": feature_names}, output / "map_model.joblib"
    )

    score_target = next(
        (name for name in ("team_a_round_diff", "round_diff") if name in frame.columns),
        None,
    )
    if score_target is not None:
        score_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        learning_rate=0.06,
                        max_iter=250,
                        max_leaf_nodes=15,
                        l2_regularization=0.5,
                        random_state=703,
                    ),
                ),
            ]
        )
        # Fit only on the original training period. Validation and test remain
        # chronologically later, matching the real prediction setting.
        score_pipeline.fit(x.iloc[train_slice], frame[score_target].iloc[train_slice])
        score_predictions = score_pipeline.predict(x.iloc[test_slice])
        metrics["score_model"] = regression_metrics(
            frame[score_target].iloc[test_slice].to_numpy(), score_predictions
        )
        metrics["model_consistency"] = prediction_consistency(
            probabilities, score_predictions
        )
        joblib.dump(
            {"pipeline": score_pipeline, "feature_names": feature_names},
            output / "score_model.joblib",
        )
    else:
        metrics["score_model"] = {
            "status": "not_trained",
            "reason": "Add team_a_round_diff or round_diff to the modeling table.",
        }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python train_model.py INPUT.csv OUTPUT_DIR")
    main(sys.argv[1], sys.argv[2])
