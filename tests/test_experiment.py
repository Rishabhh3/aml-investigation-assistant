"""Tests for the experiment helpers, on fake data."""

import numpy as np
import pandas as pd
import pytest

from src.config import (
    Config,
    EvaluationConfig,
    FeatureConfig,
    LogisticRegressionConfig,
    SplitConfig,
)
from src.data.features import build_features
from src.data.split import DataSplit, TimeSplitter
from src.models.baselines import AchRule, LogisticBaseline
from src.models.experiment import fit_and_validate
from tests.fakes import fake_transactions


@pytest.fixture(scope="module")
def config() -> Config:
    """Settings like the real config, with a fake data path."""
    return Config(
        transactions_path=None,  # type: ignore[arg-type]  # not read in these tests
        last_day=pd.Timestamp("2022-09-10"),
        split=SplitConfig(0.6, 0.2, 0.2),
        features=FeatureConfig(round_amount_unit=100, history_window_hours=24),
        evaluation=EvaluationConfig(top_n_alerts_per_day=5, decision_threshold=0.5),
        logistic_regression=LogisticRegressionConfig(c=1.0, max_iter=1000),
        random_seed=0,
    )


@pytest.fixture(scope="module")
def data(config: Config) -> DataSplit:
    """2,000 fake rows with features, split by time."""
    featured = build_features(fake_transactions(2000, seed=1), 100, 24)
    return TimeSplitter(config.split).split(featured)


def test_rule_keeps_config_threshold(data: DataSplit, config: Config) -> None:
    report = fit_and_validate(AchRule(), data, config, tune_threshold=False)

    assert report.threshold == 0.5
    assert report.validation.total_cases == data.validation["is_laundering"].sum()


def test_logistic_threshold_is_tuned(data: DataSplit, config: Config) -> None:
    model = LogisticBaseline(config.logistic_regression, seed=0)

    report = fit_and_validate(model, data, config, tune_threshold=True)

    assert 0 < report.threshold < 1
    assert report.validation.f1 > 0
    assert np.isfinite(report.validation.pr_auc)
