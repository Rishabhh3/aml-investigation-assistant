"""Tests for the transactions loader."""

from pathlib import Path

import pandas as pd
import pytest

from src.data.loader import COLUMNS, TransactionLoader

# Same layout as the real file: header line (with two "Account" columns) + 3 rows.
SAMPLE_CSV = """\
Timestamp,From Bank,Account,To Bank,Account,Amount Received,Receiving Currency,Amount Paid,Payment Currency,Payment Format,Is Laundering
2022/09/01 00:20,010,8000EBD30,010,8000EBD30,3697.34,US Dollar,3697.34,US Dollar,Reinvestment,0
2022/09/01 00:20,03208,8000F4580,001,8000F5340,0.01,US Dollar,0.01,US Dollar,Cheque,0
2022/09/02 14:05,00070,100428660,01120,8001A3A40,1250.00,Euro,1365.50,US Dollar,Wire,1
"""


# Arrange
@pytest.fixture
def sample_file(tmp_path: Path) -> Path:
    """Write the small sample CSV to a temporary folder and return its path."""
    path = tmp_path / "transactions.csv"
    path.write_text(SAMPLE_CSV)
    return path


def test_loads_all_rows_with_our_column_names(sample_file: Path) -> None:
    df = TransactionLoader(sample_file).load()

    # assert -> "this must be true". If it isn't, the test fails and pytest shows the values
    assert len(df) == 3
    assert list(df.columns) == COLUMNS


def test_bank_codes_keep_leading_zeros(sample_file: Path) -> None:
    df = TransactionLoader(sample_file).load()

    assert df.loc[0, "from_bank"] == "010"
    assert df.loc[1, "to_bank"] == "001"


def test_sender_and_receiver_accounts_are_separate(sample_file: Path) -> None:
    df = TransactionLoader(sample_file).load()

    assert df.loc[1, "from_account"] == "8000F4580"
    assert df.loc[1, "to_account"] == "8000F5340"


def test_timestamp_becomes_a_real_date(sample_file: Path) -> None:
    df = TransactionLoader(sample_file).load()

    assert pd.api.types.is_datetime64_any_dtype(df["timestamp"])
    assert df.loc[2, "timestamp"] == pd.Timestamp("2022-09-02 14:05")


def test_label_is_zero_or_one(sample_file: Path) -> None:
    df = TransactionLoader(sample_file).load()

    assert df["is_laundering"].tolist() == [0, 0, 1]


def test_nrows_reads_only_the_first_rows(sample_file: Path) -> None:
    df = TransactionLoader(sample_file).load(nrows=2)

    assert len(df) == 2


def test_missing_file_raises_clear_error(tmp_path: Path) -> None:
    loader = TransactionLoader(tmp_path / "does_not_exist.csv")

    with pytest.raises(FileNotFoundError, match="does_not_exist.csv"):
        loader.load()
