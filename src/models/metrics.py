"""Metrics for comparing laundering detectors.

Laundering is about 1 in 1,000 rows, so accuracy is useless (flagging
nothing scores 99.9%). We use precision, recall, F1, PR-AUC and the number
of cases an investigation team would catch if it reviewed the top N alerts
each day.
"""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_recall_fscore_support,
)


@dataclass(frozen=True)
class EvaluationResult:
    """All metrics for one model on one part of the data."""

    precision: float
    recall: float
    f1: float
    pr_auc: float
    caught_in_top_n: int
    total_cases: int
    top_n: int

    @property
    def top_n_recall(self) -> float:
        """Share of all laundering cases found in the daily top N alerts."""
        return self.caught_in_top_n / self.total_cases if self.total_cases else 0.0

    def as_dict(self) -> dict[str, float]:
        """Return every metric in one flat dict, handy for a results table."""
        return {**asdict(self), "top_n_recall": self.top_n_recall}


def threshold_metrics(
    y_true: np.ndarray, scores: np.ndarray, threshold: float
) -> tuple[float, float, float]:
    """Return (precision, recall, F1) when rows with score >= threshold are flagged.

    If nothing is flagged, precision is 0 rather than an error.
    """
    y_pred = (np.asarray(scores) >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    return float(precision), float(recall), float(f1)


def best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Return the score threshold with the highest F1.

    Use this on VALIDATION data only, then apply the threshold unchanged to test.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    # The last precision/recall pair has no threshold, so drop it.
    precision, recall = precision[:-1], recall[:-1]
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    return float(thresholds[np.argmax(f1)])


def pr_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Area under the precision-recall curve (sklearn's average precision).

    A random model scores about the share of positives (~0.001 here).
    """
    return float(average_precision_score(y_true, scores))


def caught_in_top_n_per_day(
    y_true: np.ndarray,
    scores: np.ndarray,
    timestamps: pd.Series,
    top_n: int,
    seed: int,
) -> int:
    """Count laundering cases among the ``top_n`` highest scores of each day.

    Equal scores are ordered at random (with ``seed``), so a model that gives
    many rows the same score gets no help from the row order.
    """
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "day": timestamps.dt.floor("D").to_numpy(),
            "score": np.asarray(scores),
            "label": np.asarray(y_true),
            "tie_break": rng.random(len(scores)),
        }
    )
    ranked = frame.sort_values(
        ["day", "score", "tie_break"], ascending=[True, False, True]
    )
    top = ranked.groupby("day").head(top_n)
    return int(top["label"].sum())


def evaluate(
    y_true: np.ndarray,
    scores: np.ndarray,
    timestamps: pd.Series,
    threshold: float,
    top_n: int,
    seed: int,
) -> EvaluationResult:
    """Compute every metric for one set of scores."""
    precision, recall, f1 = threshold_metrics(y_true, scores, threshold)
    return EvaluationResult(
        precision=precision,
        recall=recall,
        f1=f1,
        pr_auc=pr_auc(y_true, scores),
        caught_in_top_n=caught_in_top_n_per_day(
            y_true, scores, timestamps, top_n, seed
        ),
        total_cases=int(np.sum(y_true)),
        top_n=top_n,
    )
