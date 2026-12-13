"""Read project settings from configs/config.yaml."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"


@dataclass(frozen=True)
class SplitConfig:
    """Share of rows (oldest first) for each part of the split."""

    train: float
    validation: float
    test: float

    def __post_init__(self) -> None:
        shares = (self.train, self.validation, self.test)
        if any(share <= 0 for share in shares):
            raise ValueError("Every split share must be above zero.")
        if abs(sum(shares) - 1.0) > 1e-9:
            raise ValueError(f"Split shares must add up to 1, got {sum(shares)}.")


@dataclass(frozen=True)
class FeatureConfig:
    """Settings for building features."""

    round_amount_unit: float
    history_window_hours: float

    def __post_init__(self) -> None:
        if self.round_amount_unit <= 0:
            raise ValueError("round_amount_unit must be above zero.")
        if self.history_window_hours <= 0:
            raise ValueError("history_window_hours must be above zero.")


@dataclass(frozen=True)
class EvaluationConfig:
    """Settings for scoring models."""

    top_n_alerts_per_day: int
    decision_threshold: float

    def __post_init__(self) -> None:
        if self.top_n_alerts_per_day <= 0:
            raise ValueError("top_n_alerts_per_day must be above zero.")
        if not 0 < self.decision_threshold < 1:
            raise ValueError("decision_threshold must be between 0 and 1.")


@dataclass(frozen=True)
class LogisticRegressionConfig:
    """Settings for the Logistic Regression baseline."""

    c: float
    max_iter: int


@dataclass(frozen=True)
class LightGBMConfig:
    """Settings for LightGBM and its tuning grid."""

    n_estimators: int
    early_stopping_rounds: int
    grid: dict[str, list]
    warmup_days_options: list[int]

    def __post_init__(self) -> None:
        if any(days < 0 for days in self.warmup_days_options):
            raise ValueError("warmup_days_options cannot be negative.")


@dataclass(frozen=True)
class ExplainConfig:
    """Settings for SHAP explanations."""

    sample_rows: int
    top_k: int


@dataclass(frozen=True)
class Config:
    """All project settings."""

    transactions_path: Path
    last_day: pd.Timestamp
    split: SplitConfig
    features: FeatureConfig
    evaluation: EvaluationConfig
    logistic_regression: LogisticRegressionConfig
    lightgbm: LightGBMConfig
    explain: ExplainConfig
    reports_dir: Path
    models_dir: Path
    random_seed: int


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> Config:
    """Read the YAML file at ``path`` and return checked settings."""
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    return Config(
        transactions_path=PROJECT_ROOT / raw["data"]["transactions_path"],
        last_day=pd.Timestamp(raw["data"]["last_day"]),
        split=SplitConfig(**raw["split"]),
        features=FeatureConfig(**raw["features"]),
        evaluation=EvaluationConfig(**raw["evaluation"]),
        logistic_regression=LogisticRegressionConfig(
            **raw["models"]["logistic_regression"]
        ),
        lightgbm=LightGBMConfig(**raw["models"]["lightgbm"]),
        explain=ExplainConfig(**raw["explain"]),
        reports_dir=PROJECT_ROOT / raw["outputs"]["reports_dir"],
        models_dir=PROJECT_ROOT / raw["outputs"]["models_dir"],
        random_seed=raw["random_seed"],
    )
