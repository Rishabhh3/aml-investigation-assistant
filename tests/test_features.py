"""Tests for the feature builders."""

import numpy as np
import pandas as pd
import pytest

from src.data.features import ROW_FEATURES, RowFeatureBuilder, add_account_ids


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
