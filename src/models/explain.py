"""Explain the LightGBM model with SHAP.

Run with:  python -m src.models.explain   (after python -m src.models.experiment)

SHAP splits each row's score into one contribution per feature. Positive
means "pushed towards laundering". Values are in log-odds, the model's raw
score before it becomes a probability.

We explain VALIDATION rows: explaining the model does not change any choice,
and it keeps test untouched.
"""

import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.config import load_config
from src.data.features import FEATURE_COLUMNS
from src.models.experiment import LABEL, MODEL_FILE, load_dataset
from src.models.lightgbm_model import LightGBMModel
from src.models.report import markdown_table

PLOT_FILE = "shap_summary.png"
TABLE_FILE = "shap_top_features.md"


class ShapExplainer:
    """Compute SHAP values for a fitted LightGBM model."""

    def __init__(self, model: LightGBMModel) -> None:
        self.explainer = shap.TreeExplainer(model.classifier)

    def values(self, features: pd.DataFrame) -> pd.DataFrame:
        """Return one SHAP value per row and feature, same shape as ``features``."""
        with warnings.catch_warnings():
            # shap warns that its output format changed; we handle both formats below.
            warnings.filterwarnings("ignore", message=".*output has changed.*")
            raw = self.explainer.shap_values(features)
        # Some shap versions return [negative class, positive class] for binary models.
        if isinstance(raw, list):
            raw = raw[1]
        return pd.DataFrame(raw, columns=features.columns, index=features.index)


def top_features(
    sample_values: pd.DataFrame, laundering_values: pd.DataFrame, top_k: int
) -> pd.DataFrame:
    """Rank features by mean absolute SHAP value on the random sample.

    Also shows the mean SHAP on laundering rows, with its sign, to see
    which way each feature pushes for real cases.
    """
    table = pd.DataFrame(
        {
            "feature": sample_values.columns,
            "mean_abs_shap_sample": sample_values.abs().mean().to_numpy(),
            "mean_shap_laundering": laundering_values.mean().to_numpy(),
        }
    )
    table = table.sort_values("mean_abs_shap_sample", ascending=False).head(top_k)
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    return table.round(4).reset_index(drop=True)


def numeric_for_plot(features: pd.DataFrame) -> pd.DataFrame:
    """Replace category columns with their codes so the plot can colour them."""
    out = features.copy()
    for column in out.select_dtypes("category").columns:
        out[column] = out[column].cat.codes
    return out


def save_summary_plot(values: pd.DataFrame, features: pd.DataFrame, path: Path) -> None:
    """Save the SHAP beeswarm summary plot as a PNG."""
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.switch_backend("Agg")  # draw to a file only, no window
    shap.summary_plot(
        values.to_numpy(), numeric_for_plot(features), show=False, max_display=20
    )
    plt.title("SHAP summary: LightGBM on validation sample")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def write_top_features(
    table: pd.DataFrame, n_sample: int, n_cases: int, path: Path
) -> None:
    """Save the top-features table with a short explanation."""
    notes = [
        f"- Random validation sample: {n_sample:,} rows.",
        f"- Laundering rows: all {n_cases:,} in validation.",
        "- `mean_abs_shap_sample`: how much it moves typical scores (log-odds).",
        "- `mean_shap_laundering`: average push on real cases; + means laundering.",
    ]
    text = "\n\n".join(
        ["# SHAP top features (LightGBM)", "\n".join(notes), markdown_table(table)]
    )
    path.write_text(text + "\n", encoding="utf-8")


def main() -> None:
    """Explain the saved LightGBM model on validation rows."""
    config = load_config()
    model: LightGBMModel = joblib.load(config.models_dir / MODEL_FILE)
    validation = load_dataset(config).validation

    sample = validation.sample(
        n=min(config.explain.sample_rows, len(validation)),
        random_state=config.random_seed,
    )
    cases = validation[validation[LABEL] == 1]

    explainer = ShapExplainer(model)
    sample_values = explainer.values(sample[FEATURE_COLUMNS])
    case_values = explainer.values(cases[FEATURE_COLUMNS])

    save_summary_plot(
        sample_values, sample[FEATURE_COLUMNS], config.reports_dir / PLOT_FILE
    )
    table = top_features(sample_values, case_values, config.explain.top_k)
    write_top_features(table, len(sample), len(cases), config.reports_dir / TABLE_FILE)
    print(markdown_table(table))


if __name__ == "__main__":
    main()
