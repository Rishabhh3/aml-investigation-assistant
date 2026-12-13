"""Tests for the rule and Logistic Regression baselines."""

import numpy as np
import pandas as pd
import pytest

from src.config import LogisticRegressionConfig
from src.data.features import FEATURE_COLUMNS, build_features
from src.models.baselines import AchRule, LogisticBaseline
from src.models.metrics import pr_auc
from tests.fakes import fake_transactions


@pytest.fixture(scope="module")
def featured() -> pd.DataFrame:
    """2,000 fake rows with every feature built."""
    return build_features(
        fake_transactions(2000, seed=0), round_amount_unit=100, window_hours=24
    )


def make_logistic() -> LogisticBaseline:
    """A Logistic Regression baseline with default settings."""
    return LogisticBaseline(LogisticRegressionConfig(c=1.0, max_iter=1000), seed=0)


def test_rule_flags_only_ach(featured: pd.DataFrame) -> None:
    scores = AchRule().fit(featured, np.zeros(len(featured))).score(featured)

    is_ach = (featured["payment_format"] == "ACH").to_numpy()
    assert np.all(scores[is_ach] == 1.0)
    assert np.all(scores[~is_ach] == 0.0)


def test_logistic_scores_are_probabilities(featured: pd.DataFrame) -> None:
    x, y = featured[FEATURE_COLUMNS], featured["is_laundering"].to_numpy()

    scores = make_logistic().fit(x, y).score(x)

    assert scores.shape == (len(featured),)
    assert np.all((scores >= 0) & (scores <= 1))


def test_logistic_learns_the_pattern(featured: pd.DataFrame) -> None:
    train, test = featured.iloc[:1500], featured.iloc[1500:]
    model = make_logistic().fit(
        train[FEATURE_COLUMNS], train["is_laundering"].to_numpy()
    )

    result = pr_auc(
        test["is_laundering"].to_numpy(), model.score(test[FEATURE_COLUMNS])
    )

    base_rate = test["is_laundering"].mean()
    assert result > 2 * base_rate  # clearly better than random


def test_logistic_handles_missing_history_and_new_categories(
    featured: pd.DataFrame,
) -> None:
    x, y = featured[FEATURE_COLUMNS], featured["is_laundering"].to_numpy()
    model = make_logistic().fit(x, y)
    new_row = x.iloc[[0]].copy()
    new_row["sender_hours_since_last"] = np.nan
    new_row["payment_format"] = pd.Categorical(["Bitcoin"])  # never seen in training

    score = model.score(new_row)

    assert np.isfinite(score).all()


def test_class_weights_are_balanced() -> None:
    model = make_logistic()

    assert model.pipeline.named_steps["model"].class_weight == "balanced"
