"""Load the raw IBM AML transactions file."""

from pathlib import Path

import pandas as pd

COLUMNS = [
    "timestamp",
    "from_bank",
    "from_account",
    "to_bank",
    "to_account",
    "amount_received",
    "receiving_currency",
    "amount_paid",
    "payment_currency",
    "payment_format",
    "is_laundering",
]

DTYPES = {
    "from_bank": "string",
    "from_account": "string",
    "to_bank": "string",
    "to_account": "string",
    "amount_received": "float64",
    "receiving_currency": "category",
    "amount_paid": "float64",
    "payment_currency": "category",
    "payment_format": "category",
    "is_laundering": "int8",
}

TIMESTAMP_FORMAT = "%Y/%m/%d %H:%M"


class TransactionLoader:
    """Read the transactions CSV into a clean DataFrame."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self, nrows: int | None = None) -> pd.DataFrame:
        """Return the transactions. Use nrows to read only the first rows."""
        if not self.path.exists():
            raise FileNotFoundError(f"Transactions file not found: {self.path}")

        df = pd.read_csv(
            self.path,
            header=0,  # skip the file's own header line
            names=COLUMNS,  # and use our clearer names
            dtype=DTYPES,
            nrows=nrows,
        )
        df["timestamp"] = pd.to_datetime(df["timestamp"], format=TIMESTAMP_FORMAT)
        return df
