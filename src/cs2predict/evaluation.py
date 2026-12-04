from __future__ import annotations

import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)


def probability_metrics(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, object]:
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    result: dict[str, object] = {
        "log_loss": float(log_loss(y_true, probabilities, labels=[0, 1])),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "accuracy": float(accuracy_score(y_true, probabilities >= 0.5)),
    }
    result["roc_auc"] = (
        float(roc_auc_score(y_true, probabilities)) if len(np.unique(y_true)) == 2 else None
    )
    observed, predicted = calibration_curve(y_true, probabilities, n_bins=8, strategy="quantile")
    result["calibration"] = [
        {"mean_predicted": float(p), "observed_rate": float(o)}
        for p, o in zip(predicted, observed)
    ]
    return result


def regression_metrics(y_true: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    predictions = np.asarray(predictions, dtype=float)
    return {
        "mae": float(mean_absolute_error(y_true, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, predictions))),
        "r2": float(r2_score(y_true, predictions)),
    }


def prediction_consistency(
    win_probabilities: np.ndarray, predicted_round_diffs: np.ndarray
) -> dict[str, float]:
    win_probabilities = np.asarray(win_probabilities, dtype=float)
    predicted_round_diffs = np.asarray(predicted_round_diffs, dtype=float)
    classification_direction = win_probabilities >= 0.5
    score_direction = predicted_round_diffs >= 0.0
    return {
        "direction_agreement": float(np.mean(classification_direction == score_direction)),
        "conflict_rate": float(np.mean(classification_direction != score_direction)),
    }

