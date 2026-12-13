"""Build model features from cleaned transactions.

Row features look only at the transaction itself, so they cannot leak
information from other rows.

History features look at an account's earlier transactions. They only use
rows with a timestamp strictly before the current row, so a row's features
never depend on the same minute or on the future.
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

HISTORY_FEATURES = [
    "sender_payment_count",
    "sender_fan_out",
    "sender_hours_since_last",
    "receiver_payment_count",
    "receiver_fan_in",
]

FEATURE_COLUMNS = ROW_FEATURES + HISTORY_FEATURES

SECONDS_PER_HOUR = 3600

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


def build_features(
    df: pd.DataFrame, round_amount_unit: float, window_hours: float
) -> pd.DataFrame:
    """Sort by time and add every feature in ``FEATURE_COLUMNS``.

    Run this on the full cleaned data BEFORE splitting, so a validation row
    can still see its account's history from the end of the train period.
    """
    ordered = df.sort_values("timestamp", kind="stable").reset_index(drop=True)
    with_rows = RowFeatureBuilder(round_amount_unit).build(ordered)
    return HistoryFeatureBuilder(window_hours).build(with_rows)


def to_seconds(timestamps: pd.Series) -> np.ndarray:
    """Return whole seconds since the earliest timestamp, as int64."""
    seconds = timestamps.to_numpy("datetime64[s]").astype(np.int64)
    return seconds - seconds.min()


def count_open_spans(
    owner: np.ndarray, start: np.ndarray, end: np.ndarray, time: np.ndarray
) -> np.ndarray:
    """For each row ``i``, count rows ``j`` with the same owner whose span
    ``[start[j], end[j])`` contains ``time[i]``.

    Each (owner, time) pair is turned into one number, ``owner * size + time``,
    so a single sorted array holds every owner's spans one after another.
    Spans open at or before ``time`` minus spans already closed gives the
    number still open. ``owner`` must be non-negative codes and every time
    must be in ``[0, size)``.
    """
    size = int(max(end.max(), time.max())) + 1
    starts = np.sort(owner * size + start)
    ends = np.sort(owner * size + end)
    query = owner * size + time
    opened = np.searchsorted(starts, query, side="right")
    closed = np.searchsorted(ends, query, side="right")
    return (opened - closed).astype(np.int32)


def next_time_in_group(group: np.ndarray, time: np.ndarray) -> np.ndarray:
    """Return the time of the next row in the same group, or -1 if none.

    Rows at the same time in a group count as "next" for each other; that is
    fine for how we use it (see ``HistoryFeatureBuilder._distinct_counts``).
    """
    order = np.lexsort((time, group))  # sort by group, then time
    sorted_group, sorted_time = group[order], time[order]

    next_sorted = np.full(len(time), -1, dtype=np.int64)
    same_group = sorted_group[1:] == sorted_group[:-1]
    next_sorted[:-1] = np.where(same_group, sorted_time[1:], -1)

    result = np.empty_like(next_sorted)
    result[order] = next_sorted  # put back in the original row order
    return result


def seconds_since_previous(owner: np.ndarray, time: np.ndarray) -> np.ndarray:
    """Seconds since the owner's last row strictly before this one (NaN if none)."""
    size = int(time.max()) + 1
    keys = owner * size + time
    sorted_keys = np.sort(keys)
    # side="left" skips rows at exactly the same time, so only earlier rows count.
    position = np.searchsorted(sorted_keys, keys, side="left") - 1
    previous = sorted_keys[np.maximum(position, 0)]
    found = (position >= 0) & (previous // size == owner)
    return np.where(found, keys - previous, np.nan)


class HistoryFeatureBuilder:
    """Add features about each account's recent activity.

    For a row at time ``t``, the window is every transaction with time
    ``s`` where ``t - window < s < t``. The current row and every row in
    the same minute are left out, so nothing can leak from them.
    """

    def __init__(self, window_hours: float) -> None:
        self.window = int(window_hours * SECONDS_PER_HOUR)

    def build(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of ``df`` with every column in ``HISTORY_FEATURES``.

        Row order does not matter and is kept as it was.
        """
        out = add_account_ids(df) if "sender_id" not in df else df.copy()
        time = to_seconds(out["timestamp"])
        sender = pd.factorize(out["sender_id"])[0].astype(np.int64)
        receiver = pd.factorize(out["receiver_id"])[0].astype(np.int64)

        out["sender_payment_count"] = self._counts(sender, time)
        out["sender_fan_out"] = self._distinct_counts(sender, receiver, time)
        out["sender_hours_since_last"] = (
            seconds_since_previous(sender, time) / SECONDS_PER_HOUR
        )
        out["receiver_payment_count"] = self._counts(receiver, time)
        out["receiver_fan_in"] = self._distinct_counts(receiver, sender, time)
        return out

    def _counts(self, owner: np.ndarray, time: np.ndarray) -> np.ndarray:
        """Number of the owner's rows in the window before each row.

        A row at time ``s`` is in the window of a later row at ``t`` when
        ``s < t < s + window``, so its span is ``[s + 1, s + window)``.
        """
        return count_open_spans(owner, time + 1, time + self.window, time)

    def _distinct_counts(
        self, owner: np.ndarray, other: np.ndarray, time: np.ndarray
    ) -> np.ndarray:
        """Number of distinct ``other`` accounts the owner dealt with in the window.

        For each (owner, other) pair we count only its LAST row before ``t``,
        so each pair is counted once. A row at ``s`` is that last row for every
        ``t`` up to and including the pair's next row time, so its span ends
        at ``next + 1`` (or at ``s + window`` if that comes first).
        """
        pair = owner * (other.max() + 1) + other
        next_time = next_time_in_group(pair, time)
        end = time + self.window
        has_next = next_time >= 0
        end[has_next] = np.minimum(end[has_next], next_time[has_next] + 1)
        return count_open_spans(owner, time + 1, end, time)
