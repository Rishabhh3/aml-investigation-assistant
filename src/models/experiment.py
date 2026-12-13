"""Build the dataset, train every model and compare them on the same split.

Run with:  python -m src.models.experiment

Order of work:
1. Build features on the full cleaned data, then split by time.
2. Fit each model on train. Tune LightGBM settings and every threshold on
   validation only.
3. With everything fixed, score test ONCE and write the results report.
"""

from dataclasses import replace

import joblib
import numpy as np
import pandas as pd

from src.config import Config, load_config
from src.data.features import FEATURE_COLUMNS, build_features
from src.data.loader import TransactionLoader
from src.data.split import DataSplit, TimeSplitter, drop_after
from src.models.base import Scorer
from src.models.baselines import AchRule, LogisticBaseline
from src.models.lightgbm_model import TuningResult, tune_lightgbm
from src.models.metrics import EvaluationResult, best_f1_threshold, evaluate
from src.models.report import ModelReport, write_results

LABEL = "is_laundering"
RESULTS_FILE = "stage1_results.md"
MODEL_FILE = "lightgbm.joblib"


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


def features_and_labels(part: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Split one part of the data into the model inputs and the labels."""
    return part[FEATURE_COLUMNS], part[LABEL].to_numpy()


def evaluate_part(
    model: Scorer, part: pd.DataFrame, threshold: float, config: Config
) -> EvaluationResult:
    """Score one part of the split and compute every metric."""
    x, y = features_and_labels(part)
    return evaluate(
        y_true=y,
        scores=model.score(x),
        timestamps=part["timestamp"],
        threshold=threshold,
        top_n=config.evaluation.top_n_alerts_per_day,
        seed=config.random_seed,
    )


def validate(
    model: Scorer, data: DataSplit, config: Config, tune_threshold: bool
) -> ModelReport:
    """Pick the threshold on validation (if asked) and report validation metrics.

    With ``tune_threshold=False`` the config's threshold is used as it is.
    """
    threshold = config.evaluation.decision_threshold
    if tune_threshold:
        x, y = features_and_labels(data.validation)
        threshold = best_f1_threshold(y, model.score(x))
    return ModelReport(
        name=model.name,
        threshold=threshold,
        validation=evaluate_part(model, data.validation, threshold, config),
    )


def fit_and_validate(
    model: Scorer, data: DataSplit, config: Config, tune_threshold: bool
) -> ModelReport:
    """Fit on train, then validate."""
    model.fit(*features_and_labels(data.train))
    return validate(model, data, config, tune_threshold)


def add_test(
    report: ModelReport, model: Scorer, data: DataSplit, config: Config
) -> ModelReport:
    """Score test with the threshold already fixed on validation."""
    test = evaluate_part(model, data.test, report.threshold, config)
    return replace(report, test=test)


def baseline_models(config: Config) -> list[tuple[Scorer, bool]]:
    """Return each baseline with whether its threshold should be tuned."""
    return [
        (AchRule(), False),  # a rule flags or not; nothing to tune
        (LogisticBaseline(config.logistic_regression, config.random_seed), True),
    ]


def tune_on_validation(data: DataSplit, config: Config) -> TuningResult:
    """Run the LightGBM grid search using train and validation only."""
    return tune_lightgbm(
        *features_and_labels(data.train),
        *features_and_labels(data.validation),
        config=config.lightgbm,
        seed=config.random_seed,
    )


def describe_data(data: DataSplit, config: Config) -> list[str]:
    """Short notes for the top of the report."""
    notes = []
    for name, part in [
        ("Train", data.train),
        ("Validation", data.validation),
        ("Test", data.test),
    ]:
        start, end = part["timestamp"].min(), part["timestamp"].max()
        notes.append(
            f"{name}: {len(part):,} rows, {int(part[LABEL].sum()):,} laundering "
            f"({part[LABEL].mean():.3%}), {start:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M}"
        )
    top_n = config.evaluation.top_n_alerts_per_day
    notes += [
        "Models are fitted on train only.",
        "LightGBM settings and thresholds are chosen on validation only.",
        "The ACH rule keeps its fixed threshold (it flags ACH or not).",
        "Test was scored once, after all choices were fixed.",
        f"Top N alerts per day: N = {top_n}; equal scores are ordered at random.",
        "PR-AUC is average precision; random scores about the laundering share.",
    ]
    return notes


def main() -> None:
    """Train all three models, test once, write the report and save LightGBM."""
    config = load_config()
    data = load_dataset(config)

    fitted: list[tuple[Scorer, ModelReport]] = []
    for model, tune in baseline_models(config):
        fitted.append((model, fit_and_validate(model, data, config, tune)))
        print(f"done: {model.name}")

    tuning = tune_on_validation(data, config)
    best = tuning.best_model
    fitted.append((best, validate(best, data, config, tune_threshold=True)))
    print(f"done: LightGBM tuning\n{tuning.trials.to_string()}")

    # All choices are fixed now. Score test once.
    reports = [add_test(report, model, data, config) for model, report in fitted]

    results_path = config.reports_dir / RESULTS_FILE
    write_results(results_path, reports, tuning.trials, describe_data(data, config))
    config.models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, config.models_dir / MODEL_FILE)
    print(f"wrote {results_path}")
    print(results_path.read_text())


if __name__ == "__main__":
    main()
