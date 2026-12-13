"""Tests for the LightGBM model and its tuning."""

import numpy as np
import pandas as pd
import pytest

from src.config import LightGBMConfig
from src.data.features import FEATURE_COLUMNS, build_features
from src.models.lightgbm_model import LightGBMModel, tune_lightgbm
from src.models.metrics import pr_auc
from tests.fakes import fake_transactions

SMALL_PARAMS = {"num_leaves": 7, "learning_rate": 0.1, "min_child_samples": 20}


@pytest.fixture(scope="module")
def parts() -> tuple[pd.DataFrame, pd.DataFrame]:
    """3,000 fake rows with features: first 2,000 to train, rest to validate."""
    featured = build_features(fake_transactions(3000, seed=0), 100, 24)
    return featured.iloc[:2000], featured.iloc[2000:]


def xy(part: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Model inputs and labels."""
    return part[FEATURE_COLUMNS], part["is_laundering"].to_numpy()


def make_model(n_estimators: int = 50) -> LightGBMModel:
    """A small, fast LightGBM model."""
    return LightGBMModel(
        SMALL_PARAMS, n_estimators=n_estimators, early_stopping_rounds=5, seed=0
    )


def test_uses_balanced_class_weights() -> None:
    assert make_model().classifier.class_weight == "balanced"


def test_scores_are_probabilities_and_learn_the_pattern(parts) -> None:
    train, val = parts

    model = make_model().fit(*xy(train))
    scores = model.score(xy(val)[0])

    assert np.all((scores >= 0) & (scores <= 1))
    assert pr_auc(xy(val)[1], scores) > 2 * val["is_laundering"].mean()


def test_early_stopping_keeps_fewer_trees(parts) -> None:
    train, val = parts

    model = make_model(n_estimators=500).fit(*xy(train), *xy(val))

    assert model.best_iteration < 500


def test_handles_missing_history(parts) -> None:
    train, _ = parts
    model = make_model().fit(*xy(train))
    row = xy(train)[0].iloc[[0]].copy()
    row["sender_hours_since_last"] = np.nan

    assert np.isfinite(model.score(row)).all()


def test_tuning_tries_every_setting_and_keeps_the_best(parts) -> None:
    train, val = parts
    config = LightGBMConfig(
        n_estimators=50,
        early_stopping_rounds=5,
        grid={"num_leaves": [3, 15], "learning_rate": [0.1], "min_child_samples": [20]},
        warmup_days_options=[0],
    )

    result = tune_lightgbm(*xy(train), *xy(val), config=config, seed=0)

    assert len(result.trials) == 2
    best_score = pr_auc(xy(val)[1], result.best_model.score(xy(val)[0]))
    assert best_score == pytest.approx(result.trials["val_pr_auc"].max())


def test_negative_warmup_is_rejected() -> None:
    with pytest.raises(ValueError):
        LightGBMConfig(
            n_estimators=10, early_stopping_rounds=5, grid={}, warmup_days_options=[-1]
        )
