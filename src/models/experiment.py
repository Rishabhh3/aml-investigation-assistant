"""Build the dataset, train models and evaluate them on the same split.

Run with:  python -m src.models.experiment
"""

from dataclasses import dataclass

import pandas as pd

from src.config import Config, load_config
from src.data.features import FEATURE_COLUMNS, build_features
from src.data.loader import TransactionLoader
from src.data.split import DataSplit, TimeSplitter, drop_after
from src.models.base import Scorer
from src.models.baselines import AchRule, LogisticBaseline
from src.models.metrics import EvaluationResult, best_f1_threshold, evaluate

LABEL = "is_laundering"


@dataclass(frozen=True)
class ModelReport:
    """A fitted model's threshold and its validation metrics."""

    name: str
    threshold: float
    validation: EvaluationResult


def load_dataset(config: Config) -> DataSplit:
    """Load, clean, build features on the full data, THEN split by time."""
    raw = TransactionLoader(config.transactions_path).load()
    cleaned = drop_after(raw, config.last_day)
    featured = build_features(
        cleaned,
        round_amount_unit=config.features.round_amount_unit,
        window_hours=config.features.history_window_hours,
    )
    return TimeSplitter(config.split).split(featured)


def evaluate_part(
    model: Scorer, part: pd.DataFrame, threshold: float, config: Config
) -> EvaluationResult:
    """Score one part of the split and compute every metric."""
    return evaluate(
        y_true=part[LABEL].to_numpy(),
        scores=model.score(part[FEATURE_COLUMNS]),
        timestamps=part["timestamp"],
        threshold=threshold,
        top_n=config.evaluation.top_n_alerts_per_day,
        seed=config.random_seed,
    )


def fit_and_validate(
    model: Scorer, data: DataSplit, config: Config, tune_threshold: bool
) -> ModelReport:
    """Fit on train, pick the threshold on validation, report validation metrics.

    With ``tune_threshold=False`` the config's threshold is used as it is.
    """
    model.fit(data.train[FEATURE_COLUMNS], data.train[LABEL].to_numpy())
    threshold = config.evaluation.decision_threshold
    if tune_threshold:
        scores = model.score(data.validation[FEATURE_COLUMNS])
        threshold = best_f1_threshold(data.validation[LABEL].to_numpy(), scores)
    return ModelReport(
        name=model.name,
        threshold=threshold,
        validation=evaluate_part(model, data.validation, threshold, config),
    )


def baseline_models(config: Config) -> list[tuple[Scorer, bool]]:
    """Return each baseline with whether its threshold should be tuned."""
    return [
        (AchRule(), False),  # a rule flags or not; nothing to tune
        (LogisticBaseline(config.logistic_regression, config.random_seed), True),
    ]


def print_reports(reports: list[ModelReport]) -> None:
    """Print validation metrics as a small table."""
    rows = {
        r.name: {"threshold": r.threshold, **r.validation.as_dict()} for r in reports
    }
    print(pd.DataFrame(rows).T.round(4).to_string())


def main() -> None:
    """Train the baselines and print their validation results."""
    config = load_config()
    data = load_dataset(config)
    print(f"train={len(data.train):,} validation={len(data.validation):,}")
    reports = [
        fit_and_validate(model, data, config, tune)
        for model, tune in baseline_models(config)
    ]
    print_reports(reports)


if __name__ == "__main__":
    main()
