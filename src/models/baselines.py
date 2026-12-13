"""Simple models that the main model has to beat."""

from typing import Self

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import LogisticRegressionConfig
from src.data.features import HISTORY_FEATURES

# Treated as categories: one column per value.
CATEGORY_COLUMNS = ["payment_format", "payment_currency", "hour"]
# Already 0 or 1, used as they are.
FLAG_COLUMNS = ["is_cross_bank", "is_self_transfer", "is_weekend", "is_round_amount"]
# Already on a log scale, only needs scaling.
SCALE_COLUMNS = ["log_amount"]
# Counts and gaps with very long tails (up to ~26,000), so we take log first.
LOG_COLUMNS = HISTORY_FEATURES


class AchRule:
    """Rule baseline: flag every ACH payment.

    ACH has the highest laundering rate of any payment format in this data,
    so this is the "obvious rule" a bank might start with.
    """

    name = "Rule: flag all ACH"

    def fit(self, features: pd.DataFrame, labels: np.ndarray) -> Self:
        """Nothing to learn; kept so every model has the same interface."""
        return self

    def score(self, features: pd.DataFrame) -> np.ndarray:
        """Return 1.0 for ACH rows and 0.0 for all others."""
        return (features["payment_format"] == "ACH").to_numpy(dtype=float)


class LogisticBaseline:
    """Logistic Regression with class weights.

    ``class_weight="balanced"`` makes each laundering row count about 1,000
    times more than a normal row, so the model cannot just predict "normal".
    """

    name = "Logistic Regression"

    def __init__(self, config: LogisticRegressionConfig, seed: int) -> None:
        self.pipeline = Pipeline(
            [
                ("prepare", _preprocessor()),
                (
                    "model",
                    LogisticRegression(
                        C=config.c,
                        max_iter=config.max_iter,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        )

    def fit(self, features: pd.DataFrame, labels: np.ndarray) -> Self:
        """Fit the preprocessing and the model on training rows only."""
        self.pipeline.fit(features, labels)
        return self

    def score(self, features: pd.DataFrame) -> np.ndarray:
        """Return the predicted probability of laundering for each row."""
        return self.pipeline.predict_proba(features)[:, 1]


def _preprocessor() -> ColumnTransformer:
    """Turn the feature table into numbers a linear model can use.

    Missing "hours since last payment" (first payment ever) is filled with the
    training median, and an extra 0/1 column records that it was missing.
    """
    log_then_scale = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        FunctionTransformer(np.log1p),
        StandardScaler(),
    )
    return ColumnTransformer(
        [
            ("category", OneHotEncoder(handle_unknown="ignore"), CATEGORY_COLUMNS),
            ("flag", "passthrough", FLAG_COLUMNS),
            ("scale", StandardScaler(), SCALE_COLUMNS),
            ("log", log_then_scale, LOG_COLUMNS),
        ]
    )
