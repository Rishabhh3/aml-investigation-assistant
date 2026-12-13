"""Tests for the history-feature ablation."""

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from src.config import LightGBMConfig, load_config
from src.data.features import FEATURE_COLUMNS, ROW_FEATURES, build_features
from src.models.ablation import read_warmup_days, run_ablation, write_ablation
from src.models.experiment import CHOICE_FILE
from tests.fakes import fake_transactions

SMALL = LightGBMConfig(
    n_estimators=30,
    early_stopping_rounds=5,
    grid={"num_leaves": [7], "learning_rate": [0.1], "min_child_samples": [20]},
    warmup_days_options=[0],
)


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    """Ablation on 3,000 fake rows: first 2,000 train, rest validation."""
    featured = build_features(fake_transactions(3000, seed=0), 100, 24)
    sets = {"all": FEATURE_COLUMNS, "rows only": ROW_FEATURES}
    return run_ablation(featured.iloc[:2000], featured.iloc[2000:], sets, SMALL, 0)


def test_one_row_per_feature_set(table: pd.DataFrame) -> None:
    assert table["features"].tolist() == ["all", "rows only"]
    assert table["count"].tolist() == [len(FEATURE_COLUMNS), len(ROW_FEATURES)]


def test_scores_are_valid(table: pd.DataFrame) -> None:
    assert table["best_val_pr_auc"].between(0, 1).all()


def test_whole_number_settings_stay_whole(table: pd.DataFrame) -> None:
    for column in ["num_leaves", "min_child_samples", "trees"]:
        assert pd.api.types.is_integer_dtype(table[column])


def test_report_states_the_drop(table: pd.DataFrame, tmp_path: Path) -> None:
    path = tmp_path / "ablation.md"

    write_ablation(path, table, warmup_days=1)

    text = path.read_text()
    assert "1 warm-up day(s) dropped" in text
    assert f"{table['best_val_pr_auc'].iloc[1]:.4f}" in text


def test_warmup_is_read_from_the_experiment(tmp_path: Path) -> None:
    config = replace(load_config(), models_dir=tmp_path)
    (tmp_path / CHOICE_FILE).write_text(json.dumps({"warmup_days": 1}))

    assert read_warmup_days(config) == 1


def test_missing_choice_file_says_what_to_run(tmp_path: Path) -> None:
    config = replace(load_config(), models_dir=tmp_path)

    with pytest.raises(FileNotFoundError, match="src.models.experiment"):
        read_warmup_days(config)
