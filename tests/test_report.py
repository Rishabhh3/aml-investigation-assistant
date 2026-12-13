"""Tests for the Markdown results report."""

from pathlib import Path

import pandas as pd

from src.models.metrics import EvaluationResult
from src.models.report import ModelReport, markdown_table, write_results


def result(f1: float) -> EvaluationResult:
    """A made-up result with the given F1."""
    return EvaluationResult(
        precision=0.1,
        recall=0.2,
        f1=f1,
        pr_auc=0.05,
        caught_in_top_n=7,
        total_cases=50,
        top_n=100,
    )


def test_markdown_table_layout() -> None:
    table = markdown_table(pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}))

    assert table.splitlines() == ["| a | b |", "|---|---|", "| 1 | x |", "| 2 | y |"]


def test_whole_numbers_stay_whole_next_to_floats() -> None:
    table = markdown_table(pd.DataFrame({"leaves": [31], "score": [0.5]}))

    assert table.splitlines()[2] == "| 31 | 0.5 |"


def test_report_has_every_model_and_part(tmp_path: Path) -> None:
    reports = [
        ModelReport("Rule", 0.5, result(0.01), result(0.02)),
        ModelReport("LightGBM", 0.9, result(0.30), result(0.25)),
    ]
    trials = pd.DataFrame({"num_leaves": [31], "val_pr_auc": [0.123456]})
    path = tmp_path / "reports" / "results.md"

    write_results(path, reports, {"Tuning": trials}, notes=["a note"])

    text = path.read_text()
    assert "| Rule | validation |" in text
    assert "| LightGBM | test |" in text
    assert "7 / 50" in text
    assert "0.1235" in text  # trials rounded to 4 places
    assert "- a note" in text
    assert "## Tuning" in text


def test_missing_test_result_is_skipped(tmp_path: Path) -> None:
    path = tmp_path / "results.md"

    write_results(path, [ModelReport("Rule", 0.5, result(0.01))], {}, [])

    assert "| Rule | test |" not in path.read_text()
