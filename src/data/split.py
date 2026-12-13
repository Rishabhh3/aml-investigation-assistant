"""Remove the data tail and split transactions by time."""

from dataclasses import dataclass

import pandas as pd

from src.config import SplitConfig


def drop_after(df: pd.DataFrame, last_day: pd.Timestamp) -> pd.DataFrame:
    """Keep only transactions that happen on or before ``last_day``."""
    end = last_day.normalize() + pd.Timedelta(days=1)  # midnight after last_day
    return df[df["timestamp"] < end].reset_index(drop=True)


def drop_warmup(df: pd.DataFrame, days: int) -> pd.DataFrame:
    """Remove the first ``days`` days of rows, counted from the earliest row.

    Used on train only: early rows have little history behind them, so their
    history features look unlike those of later days.
    """
    start = df["timestamp"].min().normalize()
    return df[df["timestamp"] >= start + pd.Timedelta(days=days)].reset_index(drop=True)


@dataclass(frozen=True)
class DataSplit:
    """The three parts of a time-based split."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


class TimeSplitter:
    """Split transactions into train, validation and test by time.

    Oldest rows go to train and newest to test, so the model never learns
    from the future. Rows with the same timestamp always stay together.
    """

    def __init__(self, config: SplitConfig) -> None:
        self.config = config

    def split(self, df: pd.DataFrame) -> DataSplit:
        """Return the three parts, each sorted by time."""
        ordered = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
        train_end = self._cut_time(ordered, self.config.train)
        val_end = self._cut_time(ordered, self.config.train + self.config.validation)

        times = ordered["timestamp"]
        return DataSplit(
            train=ordered[times < train_end].reset_index(drop=True),
            validation=ordered[(times >= train_end) & (times < val_end)].reset_index(
                drop=True
            ),
            test=ordered[times >= val_end].reset_index(drop=True),
        )

    @staticmethod
    def _cut_time(ordered: pd.DataFrame, share: float) -> pd.Timestamp:
        """Return the timestamp of the row at ``share`` of the way through."""
        position = int(len(ordered) * share)
        return ordered["timestamp"].iloc[position]
