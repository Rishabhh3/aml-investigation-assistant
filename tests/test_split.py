"""Tests for dropping the data tail and the time-based split."""

import pandas as pd
import pytest

from src.config import SplitConfig
from src.data.split import TimeSplitter, drop_after, drop_warmup

LAST_DAY = pd.Timestamp("2022-09-10")


@pytest.fixture
def transactions() -> pd.DataFrame:
    """Ten rows a day from 1 to 12 Sept, shuffled so they are out of order."""
    times = pd.date_range("2022-09-01", "2022-09-12 23:59", freq="144min")
    df = pd.DataFrame({"timestamp": times, "is_laundering": 0})
    return df.sample(frac=1, random_state=0).reset_index(drop=True)


def test_drop_after_removes_late_rows(transactions: pd.DataFrame) -> None:
    result = drop_after(transactions, LAST_DAY)

    assert result["timestamp"].max() < pd.Timestamp("2022-09-11")


def test_drop_after_keeps_the_whole_last_day() -> None:
    df = pd.DataFrame({"timestamp": pd.to_datetime(["2022-09-10 23:59"])})

    assert len(drop_after(df, LAST_DAY)) == 1


def test_split_keeps_every_row(transactions: pd.DataFrame) -> None:
    parts = TimeSplitter(SplitConfig(0.6, 0.2, 0.2)).split(transactions)

    total = len(parts.train) + len(parts.validation) + len(parts.test)
    assert total == len(transactions)


def test_split_puts_older_rows_first(transactions: pd.DataFrame) -> None:
    parts = TimeSplitter(SplitConfig(0.6, 0.2, 0.2)).split(transactions)

    assert parts.train["timestamp"].max() < parts.validation["timestamp"].min()
    assert parts.validation["timestamp"].max() < parts.test["timestamp"].min()


def test_split_shares_are_close_to_config(transactions: pd.DataFrame) -> None:
    parts = TimeSplitter(SplitConfig(0.6, 0.2, 0.2)).split(transactions)

    assert len(parts.train) / len(transactions) == pytest.approx(0.6, abs=0.02)
    assert len(parts.test) / len(transactions) == pytest.approx(0.2, abs=0.02)


def test_same_time_rows_stay_together() -> None:
    times = pd.to_datetime(["2022-09-01 10:00"] * 5 + ["2022-09-02 10:00"] * 5)
    df = pd.DataFrame({"timestamp": times})

    parts = TimeSplitter(SplitConfig(0.3, 0.3, 0.4)).split(df)

    assert len(parts.train) in (0, 5)
    assert set(parts.train["timestamp"]).isdisjoint(parts.validation["timestamp"])


@pytest.mark.parametrize("shares", [(0.6, 0.3, 0.3), (0.8, 0.2, 0.0)])
def test_bad_shares_are_rejected(shares: tuple[float, float, float]) -> None:
    with pytest.raises(ValueError):
        SplitConfig(*shares)


def test_drop_warmup_removes_whole_first_days(transactions: pd.DataFrame) -> None:
    result = drop_warmup(transactions, days=1)

    assert result["timestamp"].min() >= pd.Timestamp("2022-09-02")
    assert len(result) == (transactions["timestamp"] >= "2022-09-02").sum()


def test_drop_warmup_zero_days_keeps_everything(transactions: pd.DataFrame) -> None:
    assert len(drop_warmup(transactions, days=0)) == len(transactions)
