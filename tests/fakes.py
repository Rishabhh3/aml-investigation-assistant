"""Shared fake data for tests."""

import numpy as np
import pandas as pd

FORMATS = ["ACH", "Cheque", "Credit Card", "Cash", "Wire"]


def fake_transactions(n_rows: int, seed: int) -> pd.DataFrame:
    """Random loader-style transactions over ten days.

    Laundering is made more likely for ACH, so a model has something to learn.
    """
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2022-09-01")
    minutes = np.sort(rng.integers(0, 10 * 24 * 60, n_rows))
    payment_format = rng.choice(FORMATS, n_rows)
    laundering_chance = np.where(payment_format == "ACH", 0.3, 0.02)
    banks = [f"{i:03d}" for i in range(3)]
    accounts = [f"A{i}" for i in range(20)]
    amount = rng.lognormal(7, 2, n_rows).round(2)
    return pd.DataFrame(
        {
            "timestamp": start + pd.to_timedelta(minutes, unit="min"),
            "from_bank": pd.array(rng.choice(banks, n_rows), dtype="string"),
            "from_account": pd.array(rng.choice(accounts, n_rows), dtype="string"),
            "to_bank": pd.array(rng.choice(banks, n_rows), dtype="string"),
            "to_account": pd.array(rng.choice(accounts, n_rows), dtype="string"),
            "amount_received": amount,
            "receiving_currency": pd.Categorical(["US Dollar"] * n_rows),
            "amount_paid": amount,
            "payment_currency": pd.Categorical(
                rng.choice(["US Dollar", "Euro"], n_rows)
            ),
            "payment_format": pd.Categorical(payment_format),
            "is_laundering": (rng.random(n_rows) < laundering_chance).astype("int8"),
        }
    )
