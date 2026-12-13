"""Tests for the SHAP explanations."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.features import FEATURE_COLUMNS, build_features
from src.models.explain import (
    ShapExplainer,
    numeric_for_plot,
    save_summary_plot,
    top_features,
    write_top_features,
)
from src.models.lightgbm_model import LightGBMModel
from tests.fakes import fake_transactions


@pytest.fixture(scope="module")
def fitted() -> tuple[LightGBMModel, pd.DataFrame]:
    """A small LightGBM model and the feature rows it was trained on."""
    featured = build_features(fake_transactions(1500, seed=0), 100, 24)
    x, y = featured[FEATURE_COLUMNS], featured["is_laundering"].to_numpy()
    params = {"num_leaves": 7, "learning_rate": 0.1, "min_child_samples": 20}
    model = LightGBMModel(params, n_estimators=30, early_stopping_rounds=5, seed=0)
    return model.fit(x, y), x


def test_shap_values_have_one_column_per_feature(fitted) -> None:
    model, x = fitted

    values = ShapExplainer(model).values(x.iloc[:50])

    assert list(values.columns) == FEATURE_COLUMNS
    assert values.shape == (50, len(FEATURE_COLUMNS))


def test_shap_values_add_up_to_the_raw_score(fitted) -> None:
    model, x = fitted
    rows = x.iloc[:50]
    explainer = ShapExplainer(model)

    total = explainer.values(rows).sum(axis=1) + explainer.explainer.expected_value
    raw = model.classifier.predict(rows, raw_score=True)

    np.testing.assert_allclose(total, raw, atol=1e-6)


def test_top_features_are_sorted_and_cut() -> None:
    sample = pd.DataFrame({"a": [1.0, -1.0], "b": [3.0, -3.0], "c": [0.0, 0.0]})
    cases = pd.DataFrame({"a": [0.5], "b": [-2.0], "c": [0.0]})

    table = top_features(sample, cases, top_k=2)

    assert table["feature"].tolist() == ["b", "a"]
    assert table["rank"].tolist() == [1, 2]
    assert table.loc[0, "mean_shap_laundering"] == -2.0  # sign is kept


def test_categories_become_numbers_for_the_plot(fitted) -> None:
    _, x = fitted

    result = numeric_for_plot(x)

    assert pd.api.types.is_integer_dtype(result["payment_format"])
    assert isinstance(x["payment_format"].dtype, pd.CategoricalDtype)  # input unchanged


def test_plot_and_table_files_are_written(fitted, tmp_path: Path) -> None:
    model, x = fitted
    rows = x.iloc[:100]
    values = ShapExplainer(model).values(rows)

    save_summary_plot(values, rows, tmp_path / "plot.png")
    write_top_features(
        top_features(values, values, top_k=3), 100, 5, tmp_path / "top.md"
    )

    assert (tmp_path / "plot.png").stat().st_size > 0
    assert "| rank | feature |" in (tmp_path / "top.md").read_text()
