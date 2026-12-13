"""LightGBM model with class weights, tuned on validation only."""

from dataclasses import dataclass
from typing import Any, Self

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid

from src.config import LightGBMConfig
from src.models.metrics import pr_auc


class LightGBMModel:
    """Gradient-boosted trees with ``class_weight="balanced"``.

    ``payment_format`` and ``payment_currency`` are pandas categories, which
    LightGBM uses directly, so no one-hot step is needed. Missing values
    (first payment ever) are also handled by the trees themselves.
    """

    name = "LightGBM"

    def __init__(
        self,
        params: dict[str, Any],
        n_estimators: int,
        early_stopping_rounds: int,
        seed: int,
    ) -> None:
        self.params = params
        self.early_stopping_rounds = early_stopping_rounds
        self.classifier = lgb.LGBMClassifier(
            n_estimators=n_estimators,
            class_weight="balanced",
            random_state=seed,
            verbosity=-1,
            **params,
        )

    def fit(
        self,
        features: pd.DataFrame,
        labels: np.ndarray,
        eval_features: pd.DataFrame | None = None,
        eval_labels: np.ndarray | None = None,
    ) -> Self:
        """Fit on training rows.

        If an eval set is given, stop adding trees once its PR-AUC has not
        improved for ``early_stopping_rounds`` rounds.
        """
        if eval_features is None:
            self.classifier.fit(features, labels)
            return self
        self.classifier.fit(
            features,
            labels,
            eval_X=eval_features,
            eval_y=eval_labels,
            eval_metric="average_precision",
            callbacks=[lgb.early_stopping(self.early_stopping_rounds, verbose=False)],
        )
        return self

    def score(self, features: pd.DataFrame) -> np.ndarray:
        """Return the predicted probability of laundering for each row."""
        return self.classifier.predict_proba(features)[:, 1]

    @property
    def best_iteration(self) -> int:
        """Number of trees kept after early stopping."""
        return int(self.classifier.best_iteration_ or self.classifier.n_estimators)


@dataclass(frozen=True)
class TuningResult:
    """The best model found and the validation score of every setting tried."""

    best_model: LightGBMModel
    trials: pd.DataFrame


def tune_lightgbm(
    train_x: pd.DataFrame,
    train_y: np.ndarray,
    val_x: pd.DataFrame,
    val_y: np.ndarray,
    config: LightGBMConfig,
    seed: int,
) -> TuningResult:
    """Try every setting in the grid and keep the best by validation PR-AUC.

    Only train and validation are used here; test is never seen.
    """
    best_model, best_score, rows = None, -1.0, []
    for params in ParameterGrid(config.grid):
        model = LightGBMModel(
            params, config.n_estimators, config.early_stopping_rounds, seed
        )
        model.fit(train_x, train_y, val_x, val_y)
        score = pr_auc(val_y, model.score(val_x))
        rows.append({**params, "trees": model.best_iteration, "val_pr_auc": score})
        if score > best_score:
            best_model, best_score = model, score
    trials = pd.DataFrame(rows).sort_values("val_pr_auc", ascending=False)
    return TuningResult(best_model=best_model, trials=trials.reset_index(drop=True))
