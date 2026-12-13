"""Write model results as a Markdown report."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.models.metrics import EvaluationResult


@dataclass(frozen=True)
class ModelReport:
    """A model's chosen threshold and its metrics on validation and test."""

    name: str
    threshold: float
    validation: EvaluationResult
    test: EvaluationResult | None = None


def markdown_table(frame: pd.DataFrame) -> str:
    """Return ``frame`` as a Markdown table (no extra library needed)."""
    header = "| " + " | ".join(str(c) for c in frame.columns) + " |"
    divider = "|" + "|".join("---" for _ in frame.columns) + "|"
    # itertuples keeps each column's own type, so whole numbers stay "50" not "50.0".
    rows = [
        "| " + " | ".join(str(v) for v in row) + " |"
        for row in frame.itertuples(index=False)
    ]
    return "\n".join([header, divider, *rows])


def results_frame(reports: list[ModelReport]) -> pd.DataFrame:
    """One row per model and part (validation, test), metrics rounded."""
    rows = []
    for report in reports:
        parts = {"validation": report.validation, "test": report.test}
        for part_name, result in parts.items():
            if result is None:
                continue
            rows.append(
                {
                    "Model": report.name,
                    "Part": part_name,
                    "Threshold": f"{report.threshold:.4f}",
                    "Precision": f"{result.precision:.4f}",
                    "Recall": f"{result.recall:.4f}",
                    "F1": f"{result.f1:.4f}",
                    "PR-AUC": f"{result.pr_auc:.4f}",
                    f"Caught in top {result.top_n}/day": (
                        f"{result.caught_in_top_n} / {result.total_cases}"
                    ),
                }
            )
    return pd.DataFrame(rows)


def write_results(
    path: Path,
    reports: list[ModelReport],
    tables: dict[str, pd.DataFrame],
    notes: list[str],
) -> None:
    """Write notes, the results table, then each extra table under its title."""
    path.parent.mkdir(parents=True, exist_ok=True)
    parts = [
        "# Stage 1 results",
        "\n".join(f"- {note}" for note in notes),
        "## Results",
        markdown_table(results_frame(reports)),
    ]
    for title, table in tables.items():
        parts += [f"## {title}", markdown_table(table.round(4))]
    text = "\n\n".join(parts)
    path.write_text(text + "\n", encoding="utf-8")
