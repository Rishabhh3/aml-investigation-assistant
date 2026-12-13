"""Build model features from cleaned transactions.

Row features look only at the transaction itself, so they cannot leak
information from other rows.
"""

import numpy as np
import pandas as pd

ROW_FEATURES = [
    "log_amount",
    "payment_format",
    "payment_currency",
    "is_cross_bank",
    "is_self_transfer",
    "hour",
    "is_weekend",
    "is_round_amount",
]

# Saturday is 5 and Sunday is 6 in pandas' day_of_week.
FIRST_WEEKEND_DAY = 5


def add_account_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``sender_id`` and ``receiver_id`` columns (bank + account).

    Account numbers alone are not fully unique, so we join them with the bank.
    """
    out = df.copy()
    out["sender_id"] = out["from_bank"] + "_" + out["from_account"]
    out["receiver_id"] = out["to_bank"] + "_" + out["to_account"]
    return out


class RowFeatureBuilder:
    """Add features that describe a single transaction on its own."""

    def __init__(self, round_amount_unit: float) -> None:
        self.round_amount_unit = round_amount_unit

    def build(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of ``df`` with every column in ``ROW_FEATURES``."""
        out = add_account_ids(df)
        out["log_amount"] = np.log1p(out["amount_paid"])
        out["is_cross_bank"] = (out["from_bank"] != out["to_bank"]).astype("int8")
        out["is_self_transfer"] = (out["sender_id"] == out["receiver_id"]).astype(
            "int8"
        )
        out["hour"] = out["timestamp"].dt.hour.astype("int8")
        out["is_weekend"] = (
            out["timestamp"].dt.day_of_week >= FIRST_WEEKEND_DAY
        ).astype("int8")
        out["is_round_amount"] = self._is_round(out["amount_paid"])
        return out

    def _is_round(self, amount: pd.Series) -> pd.Series:
        """Return 1 where ``amount`` is a whole multiple of the round unit."""
        remainder = np.mod(amount, self.round_amount_unit)
        is_round = (amount > 0) & np.isclose(remainder, 0)
        return pd.Series(is_round, index=amount.index).astype("int8")
