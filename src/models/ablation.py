"""Ablation: how much do the history features help LightGBM?

Run with:  python -m src.models.ablation   (after python -m src.models.experiment)

SHAP shows which features a model USES. An ablation shows how much they are
WORTH: train the same model again without them and compare validation PR-AUC.
Each feature set gets the full tuning grid, so the comparison is fair.
Test is never used here.
"""

import json
from pathlib import Path

import pandas as pd

from src.config import Config, LightGBMConfig, load_config
from src.data.features import FEATURE_COLUMNS, ROW_FEATURES
from src.data.split import drop_warmup
from src.models.experiment import CHOICE_FILE, LABEL, load_dataset
from src.models.lightgbm_model import tune_lightgbm
from src.models.report import markdown_table

ABLATION_FILE = "ablation.md"

FEATURE_SETS = {
    "All 13 features": FEATURE_COLUMNS,
    "Row features only (no history)": ROW_FEATURES,
}


def run_ablation(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    feature_sets: dict[str, list[str]],
    config: LightGBMConfig,
    seed: int,
) -> pd.DataFrame:
    """Tune LightGBM on each feature set; one row per set with its best result."""
    rows = []
    for name, columns in feature_sets.items():
        tuning = tune_lightgbm(
            train[columns],
            train[LABEL].to_numpy(),
            validation[columns],
            validation[LABEL].to_numpy(),
            config=config,
            seed=seed,
        )
        best = tuning.trials.iloc[0]  # trials are sorted, best first
        rows.append(
            {
                "features": name,
                "count": len(columns),
                "best_val_pr_auc": best["val_pr_auc"],
                # A row of mixed numbers comes back as floats, so whole numbers
                # are turned back into int (31, not 31.0).
                "num_leaves": int(best["num_leaves"]),
                "learning_rate": best["learning_rate"],
                "min_child_samples": int(best["min_child_samples"]),
                "trees": int(best["trees"]),
            }
        )
    return pd.DataFrame(rows)


def read_warmup_days(config: Config) -> int:
    """Return the warm-up chosen by the experiment, so both use the same train."""
    path = config.models_dir / CHOICE_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found: run python -m src.models.experiment first."
        )
    return int(json.loads(path.read_text(encoding="utf-8"))["warmup_days"])


def write_ablation(path: Path, table: pd.DataFrame, warmup_days: int) -> None:
    """Save the ablation table with a short explanation."""
    full, reduced = table["best_val_pr_auc"].iloc[0], table["best_val_pr_auc"].iloc[1]
    notes = [
        "- LightGBM, tuned on the same grid for each feature set, validation only.",
        f"- Train with {warmup_days} warm-up day(s) dropped, as in the final model.",
        f"- Validation PR-AUC: {full:.4f} with history, {reduced:.4f} without.",
    ]
    text = "\n\n".join(
        [
            "# Ablation: history features",
            "\n".join(notes),
            markdown_table(table.round(4)),
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")


def main() -> None:
    """Run the ablation on train and validation, and save the report."""
    config = load_config()
    warmup_days = read_warmup_days(config)
    data = load_dataset(config)
    train = drop_warmup(data.train, warmup_days)
    table = run_ablation(
        train, data.validation, FEATURE_SETS, config.lightgbm, config.random_seed
    )
    path = config.reports_dir / ABLATION_FILE
    write_ablation(path, table, warmup_days)
    print(path.read_text())


if __name__ == "__main__":
    main()
