"""The interface every model in this project follows."""

from typing import Protocol, Self

import numpy as np
import pandas as pd


class Scorer(Protocol):
    """Something that learns from rows and gives each row a laundering score.

    A higher score means more suspicious. Scores are compared to a threshold
    for precision/recall/F1 and ranked for the daily top N alerts.
    """

    name: str

    def fit(self, features: pd.DataFrame, labels: np.ndarray) -> Self:
        """Learn from training rows and return the fitted model."""
        ...

    def score(self, features: pd.DataFrame) -> np.ndarray:
        """Return one score per row, between 0 and 1."""
        ...
