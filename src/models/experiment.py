"""Build the dataset, train every model and compare them on the same split.

Run with:  python -m src.models.experiment

Order of work:
1. Build features on the full cleaned data, then split by time.
2. Fit each model on train. Tune LightGBM settings, its warm-up and every
   threshold on validation only.
3. With everything fixed, score test and write the results report.
"""

import json
from dataclasses import dataclass, replace

import joblib
import numpy as np
import pandas as pd

from src.config import Config, load_config
from src.data.features import FEATURE_COLUMNS, build_features
from src.data.loader import TransactionLoader
from src.data.split import DataSplit, TimeSplitter, drop_after, drop_warmup
from src.models.base import Scorer
from src.models.baselines import AchRule, LogisticBaseline
from src.models.lightgbm_model import TuningResult, tune_lightgbm
from src.models.metrics import EvaluationResult, best_f1_threshold, evaluate
from src.models.report import ModelReport, write_results

LABEL = "is_laundering"
RESULTS_FILE = "stage1_results.md"
MODEL_FILE = "lightgbm.joblib"
CHOICE_FILE = "lightgbm_choice.json"
TEST_NOTE = (
    "Test was re-scored once more on 2026-12-13, after the LightGBM warm-up "
    "comparison was added; every choice was still made on validation only."
)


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


@dataclass(frozen=True)
class WarmupResult:
    """LightGBM tuned on train with the first ``days`` days left out."""

    days: int
    train_rows: int
    tuning: TuningResult

    @property
    def best_score(self) -> float:
        """Best validation PR-AUC over the tuning grid."""
        return float(self.tuning.trials["val_pr_auc"].max())


def tune_with_warmup(data: DataSplit, config: Config, days: int) -> WarmupResult:
    """Drop the first ``days`` days of train, then run the LightGBM grid search.

    Only train and validation are used; test is never seen.
    """
    train = drop_warmup(data.train, days)
    tuning = tune_lightgbm(
        *features_and_labels(train),
        *features_and_labels(data.validation),
        config=config.lightgbm,
        seed=config.random_seed,
    )
    return WarmupResult(days=days, train_rows=len(train), tuning=tuning)


def choose_warmup(data: DataSplit, config: Config) -> tuple[WarmupResult, pd.DataFrame]:
    """Try every warm-up option and keep the best by validation PR-AUC.

    On a tie the earlier option in the config wins (fewer days dropped).
    Also returns a small table of every option, for the report.
    """
    results = [
        tune_with_warmup(data, config, days)
        for days in config.lightgbm.warmup_days_options
    ]
    best = max(results, key=lambda r: r.best_score)
    summary = pd.DataFrame(
        [
            {
                "warmup_days_dropped": r.days,
                "train_rows": r.train_rows,
                "best_val_pr_auc": r.best_score,
                "chosen": "yes" if r is best else "",
            }
            for r in results
        ]
    )
    return best, summary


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
        "LightGBM settings, its warm-up and thresholds are chosen on validation only.",
        "The warm-up applies to LightGBM only; the rule and LR use all of train.",
        "The ACH rule keeps its fixed threshold (it flags ACH or not).",
        TEST_NOTE,
        f"Top N alerts per day: N = {top_n}; equal scores are ordered at random.",
        "PR-AUC is average precision; random scores about the laundering share.",
    ]
    return notes


def save_model(model: Scorer, warmup_days: int, config: Config) -> None:
    """Save the final LightGBM and the warm-up it was trained with (git-ignored)."""
    config.models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, config.models_dir / MODEL_FILE)
    choice = {"warmup_days": warmup_days}
    (config.models_dir / CHOICE_FILE).write_text(json.dumps(choice), encoding="utf-8")


def main() -> None:
    """Train all three models, score test, write the report and save LightGBM."""
    config = load_config()
    data = load_dataset(config)

    fitted: list[tuple[Scorer, ModelReport]] = []
    for model, tune in baseline_models(config):
        fitted.append((model, fit_and_validate(model, data, config, tune)))
        print(f"done: {model.name}")

    chosen, warmup_table = choose_warmup(data, config)
    best = chosen.tuning.best_model
    fitted.append((best, validate(best, data, config, tune_threshold=True)))
    print(f"done: LightGBM warm-up choice\n{warmup_table.to_string()}")

    # All choices are fixed now. Score test.
    reports = [add_test(report, model, data, config) for model, report in fitted]

    results_path = config.reports_dir / RESULTS_FILE
    tables = {
        "LightGBM warm-up choice (validation PR-AUC)": warmup_table,
        f"LightGBM tuning with {chosen.days} warm-up day(s) dropped "
        "(validation PR-AUC)": chosen.tuning.trials,
    }
    write_results(results_path, reports, tables, describe_data(data, config))
    save_model(best, chosen.days, config)
    print(f"wrote {results_path}")
    print(results_path.read_text())


if __name__ == "__main__":
    main()
