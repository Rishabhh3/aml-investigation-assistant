"""Tests for the experiment helpers, on fake data."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import (
    Config,
    EvaluationConfig,
    ExplainConfig,
    FeatureConfig,
    LightGBMConfig,
    LogisticRegressionConfig,
    SplitConfig,
)
from src.data.features import build_features
from src.data.split import DataSplit, TimeSplitter
from src.models.baselines import AchRule, LogisticBaseline
from src.models.experiment import (
    CHOICE_FILE,
    MODEL_FILE,
    add_test,
    choose_warmup,
    fit_and_validate,
    save_model,
    tune_with_warmup,
    validate,
)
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
        lightgbm=LightGBMConfig(
            n_estimators=30,
            early_stopping_rounds=5,
            grid={"num_leaves": [7], "learning_rate": [0.1], "min_child_samples": [20]},
            warmup_days_options=[0, 1],
        ),
        explain=ExplainConfig(sample_rows=100, top_k=5),
        reports_dir=None,  # type: ignore[arg-type]  # not written in these tests
        models_dir=None,  # type: ignore[arg-type]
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


def test_test_uses_the_validation_threshold(data: DataSplit, config: Config) -> None:
    model = LogisticBaseline(config.logistic_regression, seed=0)
    report = fit_and_validate(model, data, config, tune_threshold=True)

    with_test = add_test(report, model, data, config)

    assert with_test.threshold == report.threshold
    assert with_test.validation == report.validation
    assert with_test.test.total_cases == data.test["is_laundering"].sum()


def test_warmup_choice_never_sees_test(data: DataSplit, config: Config) -> None:
    # Make test labels nonsense: the warm-up choice must not change at all.
    broken = DataSplit(
        train=data.train,
        validation=data.validation,
        test=data.test.assign(is_laundering=1),
    )

    best, summary = choose_warmup(data, config)
    best_broken, summary_broken = choose_warmup(broken, config)

    pd.testing.assert_frame_equal(summary, summary_broken)
    assert best.days == best_broken.days
    report = validate(best.tuning.best_model, data, config, tune_threshold=True)
    assert 0 < report.threshold < 1


def test_warmup_keeps_the_best_validation_score(
    data: DataSplit, config: Config
) -> None:
    best, summary = choose_warmup(data, config)

    assert summary["warmup_days_dropped"].tolist() == [0, 1]
    assert best.best_score == summary["best_val_pr_auc"].max()
    assert summary.loc[summary["chosen"] == "yes", "warmup_days_dropped"].item() == (
        best.days
    )


def test_warmup_drops_the_first_day_of_train(data: DataSplit, config: Config) -> None:
    result = tune_with_warmup(data, config, days=1)

    first_day = data.train["timestamp"].min().normalize()
    expected = (data.train["timestamp"] >= first_day + pd.Timedelta(days=1)).sum()
    assert result.train_rows == expected < len(data.train)


def test_save_model_records_the_warmup(
    data: DataSplit, config: Config, tmp_path: Path
) -> None:
    best, _ = choose_warmup(data, config)
    local = replace(config, models_dir=tmp_path)

    save_model(best.tuning.best_model, best.days, local)

    assert (tmp_path / MODEL_FILE).exists()
    assert json.loads((tmp_path / CHOICE_FILE).read_text()) == {
        "warmup_days": best.days
    }
