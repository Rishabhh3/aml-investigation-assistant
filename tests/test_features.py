"""Tests for the feature builders."""

import numpy as np
import pandas as pd
import pytest

from src.data.features import (
    FEATURE_COLUMNS,
    HISTORY_FEATURES,
    ROW_FEATURES,
    HistoryFeatureBuilder,
    RowFeatureBuilder,
    add_account_ids,
    build_features,
)
from tests.fakes import fake_transactions


@pytest.fixture
def transactions() -> pd.DataFrame:
    """Four small transactions with the same columns as the loader returns."""
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2022-09-01 09:15",  # Thursday
                    "2022-09-03 23:40",  # Saturday
                    "2022-09-04 00:05",  # Sunday
                    "2022-09-05 13:00",  # Monday
                ]
            ),
            "from_bank": pd.array(["010", "010", "020", "030"], dtype="string"),
            "from_account": pd.array(["A", "A", "B", "C"], dtype="string"),
            "to_bank": pd.array(["010", "020", "020", "031"], dtype="string"),
            "to_account": pd.array(["A", "B", "C", "C"], dtype="string"),
            "amount_paid": [1000.0, 1234.56, 0.0, 99.99],
            "payment_currency": pd.Categorical(["US Dollar"] * 3 + ["Euro"]),
            "payment_format": pd.Categorical(["ACH", "Wire", "Cash", "Cheque"]),
            "is_laundering": [0, 1, 0, 0],
        }
    )


@pytest.fixture
def features(transactions: pd.DataFrame) -> pd.DataFrame:
    """Row features built with a round unit of 100."""
    return RowFeatureBuilder(round_amount_unit=100).build(transactions)


def test_account_id_joins_bank_and_account(transactions: pd.DataFrame) -> None:
    result = add_account_ids(transactions)

    assert result.loc[0, "sender_id"] == "010_A"
    assert result.loc[3, "receiver_id"] == "031_C"


def test_every_row_feature_is_added(features: pd.DataFrame) -> None:
    assert set(ROW_FEATURES) <= set(features.columns)


def test_input_is_not_changed(transactions: pd.DataFrame) -> None:
    before = transactions.copy()

    RowFeatureBuilder(round_amount_unit=100).build(transactions)

    pd.testing.assert_frame_equal(transactions, before)


def test_log_amount(features: pd.DataFrame) -> None:
    assert features.loc[0, "log_amount"] == pytest.approx(np.log1p(1000.0))
    assert features.loc[2, "log_amount"] == 0.0  # zero amount stays finite


def test_cross_bank(features: pd.DataFrame) -> None:
    assert features["is_cross_bank"].tolist() == [0, 1, 0, 1]


def test_self_transfer_needs_same_bank_and_account(features: pd.DataFrame) -> None:
    # Row 3 has the same account "C" but a different bank, so it is not a self-transfer.
    assert features["is_self_transfer"].tolist() == [1, 0, 0, 0]


def test_hour_and_weekend(features: pd.DataFrame) -> None:
    assert features["hour"].tolist() == [9, 23, 0, 13]
    assert features["is_weekend"].tolist() == [0, 1, 1, 0]


def test_round_amount(features: pd.DataFrame) -> None:
    # 1000 is round; 1234.56 and 99.99 are not; 0 is not counted as round.
    assert features["is_round_amount"].tolist() == [1, 0, 0, 0]


def test_categories_are_kept(features: pd.DataFrame) -> None:
    assert isinstance(features["payment_format"].dtype, pd.CategoricalDtype)
    assert isinstance(features["payment_currency"].dtype, pd.CategoricalDtype)


# ---------- History features ----------


def make_payments(rows: list[tuple[str, str, str]]) -> pd.DataFrame:
    """Build transactions from (time, sender, receiver); all at bank "001"."""
    times, senders, receivers = zip(*rows)
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(list(times)),
            "from_bank": pd.array(["001"] * len(rows), dtype="string"),
            "from_account": pd.array(senders, dtype="string"),
            "to_bank": pd.array(["001"] * len(rows), dtype="string"),
            "to_account": pd.array(receivers, dtype="string"),
        }
    )


def random_payments(n_rows: int, seed: int) -> pd.DataFrame:
    """Random payments among a few accounts over three days, with many ties."""
    rng = np.random.default_rng(seed)
    minutes = rng.integers(0, 3 * 24 * 60, n_rows) // 30 * 30  # force same-time rows
    accounts = [f"A{i}" for i in range(6)]
    rows = [
        (
            str(pd.Timestamp("2022-09-01") + pd.Timedelta(minutes=int(m))),
            rng.choice(accounts),
            rng.choice(accounts),
        )
        for m in minutes
    ]
    return make_payments(rows)


def slow_history(df: pd.DataFrame, window_hours: float) -> pd.DataFrame:
    """Simple loop version of the history features, used to check the fast one."""
    df = add_account_ids(df)
    window = pd.Timedelta(hours=window_hours)
    results = []
    for _, row in df.iterrows():
        t = row["timestamp"]
        past = df[df["timestamp"] < t]
        recent = past[past["timestamp"] > t - window]
        sent = recent[recent["sender_id"] == row["sender_id"]]
        received = recent[recent["receiver_id"] == row["receiver_id"]]
        sender_past = past[past["sender_id"] == row["sender_id"]]
        gap = t - sender_past["timestamp"].max() if len(sender_past) else None
        results.append(
            {
                "sender_payment_count": len(sent),
                "sender_fan_out": sent["receiver_id"].nunique(),
                "sender_hours_since_last": (
                    gap / pd.Timedelta(hours=1) if gap is not None else np.nan
                ),
                "receiver_payment_count": len(received),
                "receiver_fan_in": received["sender_id"].nunique(),
            }
        )
    return pd.DataFrame(results)


def test_every_history_feature_is_added() -> None:
    df = make_payments([("2022-09-01 10:00", "A", "B")])

    result = HistoryFeatureBuilder(window_hours=24).build(df)

    assert set(HISTORY_FEATURES) <= set(result.columns)


def test_hand_worked_example() -> None:
    df = make_payments(
        [
            ("2022-09-01 10:00", "A", "B"),
            ("2022-09-01 11:00", "A", "B"),
            ("2022-09-01 12:00", "A", "C"),
            ("2022-09-01 13:00", "D", "C"),
            ("2022-09-01 14:00", "A", "C"),
        ]
    )

    result = HistoryFeatureBuilder(window_hours=24).build(df)
    last = result.iloc[4]  # A pays C at 14:00

    assert last["sender_payment_count"] == 3  # A paid at 10, 11, 12
    assert last["sender_fan_out"] == 2  # to B and C
    assert last["sender_hours_since_last"] == 2.0  # last at 12:00
    assert last["receiver_payment_count"] == 2  # C got paid at 12 and 13
    assert last["receiver_fan_in"] == 2  # from A and D


def test_first_payment_has_no_history() -> None:
    df = make_payments([("2022-09-01 10:00", "A", "B")])

    row = HistoryFeatureBuilder(window_hours=24).build(df).iloc[0]

    assert row["sender_payment_count"] == 0
    assert row["receiver_fan_in"] == 0
    assert np.isnan(row["sender_hours_since_last"])


def test_same_minute_rows_are_not_counted() -> None:
    df = make_payments([("2022-09-01 10:00", "A", "B"), ("2022-09-01 10:00", "A", "C")])

    result = HistoryFeatureBuilder(window_hours=24).build(df)

    assert result["sender_payment_count"].tolist() == [0, 0]
    assert result["sender_fan_out"].tolist() == [0, 0]


def test_rows_older_than_the_window_are_dropped() -> None:
    df = make_payments(
        [
            ("2022-09-01 10:00", "A", "B"),  # exactly 24h before: outside
            ("2022-09-01 10:01", "A", "C"),  # just inside
            ("2022-09-02 10:00", "A", "D"),
        ]
    )

    last = HistoryFeatureBuilder(window_hours=24).build(df).iloc[2]

    assert last["sender_payment_count"] == 1
    assert last["sender_fan_out"] == 1
    # Time since last payment is not limited to the window.
    assert last["sender_hours_since_last"] == pytest.approx(23 + 59 / 60)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fast_version_matches_simple_loop(seed: int) -> None:
    df = random_payments(n_rows=150, seed=seed)

    fast = HistoryFeatureBuilder(window_hours=24).build(df)[HISTORY_FEATURES]
    slow = slow_history(df, window_hours=24)

    pd.testing.assert_frame_equal(fast, slow, check_dtype=False)


def test_future_rows_never_change_past_features() -> None:
    past = random_payments(n_rows=150, seed=0)
    cutoff = past["timestamp"].max()
    future = random_payments(n_rows=150, seed=1)
    future["timestamp"] = (
        cutoff
        + pd.Timedelta(minutes=1)
        + (future["timestamp"] - future["timestamp"].min())
    )
    builder = HistoryFeatureBuilder(window_hours=24)

    alone = builder.build(past)[HISTORY_FEATURES]
    with_future = builder.build(pd.concat([past, future], ignore_index=True))

    pd.testing.assert_frame_equal(
        with_future[HISTORY_FEATURES].iloc[: len(past)], alone
    )


def test_row_order_does_not_matter() -> None:
    df = random_payments(n_rows=150, seed=3)
    builder = HistoryFeatureBuilder(window_hours=24)

    in_order = builder.build(df)[HISTORY_FEATURES]
    shuffled = df.sample(frac=1, random_state=0)
    reordered = builder.build(shuffled)[HISTORY_FEATURES].loc[df.index]

    pd.testing.assert_frame_equal(reordered, in_order)


def test_build_features_sorts_by_time_and_adds_everything() -> None:
    df = fake_transactions(300, seed=0).sample(frac=1, random_state=0)

    result = build_features(df, round_amount_unit=100, window_hours=24)

    assert result["timestamp"].is_monotonic_increasing
    assert set(FEATURE_COLUMNS) <= set(result.columns)
    assert len(result) == len(df)
