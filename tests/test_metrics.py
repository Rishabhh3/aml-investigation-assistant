"""Tests for the model metrics."""

import numpy as np
import pandas as pd
import pytest

from src.models.metrics import (
    best_f1_threshold,
    caught_in_top_n_per_day,
    evaluate,
    pr_auc,
    threshold_metrics,
)


def two_days() -> pd.Series:
    """Three rows on 1 Sept, then three rows on 2 Sept."""
    return pd.Series(
        pd.to_datetime(
            [
                "2022-09-01 08:00",
                "2022-09-01 12:00",
                "2022-09-01 23:59",
                "2022-09-02 00:00",
                "2022-09-02 09:00",
                "2022-09-02 18:00",
            ]
        )
    )


def test_threshold_metrics_by_hand() -> None:
    y_true = np.array([1, 1, 0, 0])
    scores = np.array([0.9, 0.2, 0.8, 0.1])  # flags rows 0 and 2

    precision, recall, f1 = threshold_metrics(y_true, scores, threshold=0.5)

    assert precision == 0.5  # 1 of 2 flags is right
    assert recall == 0.5  # 1 of 2 cases found
    assert f1 == 0.5


def test_score_equal_to_threshold_is_flagged() -> None:
    precision, recall, _ = threshold_metrics(
        np.array([1, 0]), np.array([0.5, 0.1]), 0.5
    )

    assert precision == 1.0
    assert recall == 1.0


def test_flagging_nothing_gives_zero_not_error() -> None:
    precision, recall, f1 = threshold_metrics(np.array([1, 0]), np.zeros(2), 0.5)

    assert (precision, recall, f1) == (0.0, 0.0, 0.0)


def test_pr_auc_perfect_and_worst() -> None:
    y_true = np.array([0, 0, 1, 1])

    assert pr_auc(y_true, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert pr_auc(y_true, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(0.5, abs=0.1)


def test_top_n_is_counted_per_day() -> None:
    y_true = np.array([1, 0, 1, 0, 1, 1])
    scores = np.array([0.9, 0.5, 0.1, 0.8, 0.7, 0.2])

    caught = caught_in_top_n_per_day(y_true, scores, two_days(), top_n=1, seed=0)

    # Day 1 top: row 0 (case). Day 2 top: row 3 (not a case).
    assert caught == 1


def test_top_n_larger_than_a_day_takes_the_whole_day() -> None:
    y_true = np.array([1, 0, 1, 0, 1, 1])

    caught = caught_in_top_n_per_day(y_true, np.zeros(6), two_days(), top_n=10, seed=0)

    assert caught == 4


def test_ties_are_broken_at_random_not_by_row_order() -> None:
    # 1,000 equal scores on one day; the 100 cases are the first rows.
    n = 1000
    y_true = np.zeros(n, dtype=int)
    y_true[:100] = 1
    times = pd.Series(pd.to_datetime(["2022-09-01 10:00"] * n))

    caught = caught_in_top_n_per_day(y_true, np.ones(n), times, top_n=100, seed=0)

    # Row order would give 100. Random order gives about 10 (100 x 10%).
    assert caught < 30


def test_evaluate_collects_everything() -> None:
    y_true = np.array([1, 0, 1, 0, 1, 1])
    scores = np.array([0.9, 0.5, 0.1, 0.8, 0.7, 0.2])

    result = evaluate(y_true, scores, two_days(), threshold=0.5, top_n=1, seed=0)

    assert result.total_cases == 4
    assert result.caught_in_top_n == 1
    assert result.top_n_recall == 0.25
    assert result.as_dict()["top_n"] == 1


def test_best_f1_threshold_separates_clean_scores() -> None:
    y_true = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8])

    threshold = best_f1_threshold(y_true, scores)

    _, _, f1 = threshold_metrics(y_true, scores, threshold)
    assert f1 == 1.0
    assert threshold == 0.7
