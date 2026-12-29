"""Load historical market data from local CSV files. No network access."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

OPTIONAL_COLUMNS = ("sentiment", "tick_imbalance", "implied_volatility")


def load_ohlcv(path: str | Path) -> pd.DataFrame:
    """Read a daily OHLCV CSV saved from a free or low-cost historical data source.

    Required columns: date, open, high, low, close, volume.
    Optional columns: sentiment (-1 to 1), tick_imbalance (-1 to 1),
    implied_volatility (annualized fraction). Every row must describe values
    known by the close of its date.
    """
    frame = pd.read_csv(path)
    frame.columns = [str(c).strip().lower() for c in frame.columns]
    required = ["date", "open", "high", "low", "close", "volume"]
    missing = [c for c in required if c not in frame.columns]
    if missing:
        raise ValueError(f"Missing CSV columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("The CSV contains no rows.")

    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    if frame["date"].isna().any():
        raise ValueError("Missing dates in CSV.")
    frame = frame.set_index("date").sort_index()
    if frame.index.has_duplicates:
        raise ValueError("Duplicate dates in CSV.")

    columns = required[1:] + [c for c in OPTIONAL_COLUMNS if c in frame.columns]
    frame = frame[columns].apply(pd.to_numeric, errors="raise").astype(float)
    defaults = {"sentiment": 0.0, "tick_imbalance": 0.0, "implied_volatility": 0.20}
    for c, default in defaults.items():
        if c not in frame.columns:
            frame[c] = default

    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Market data contains missing or non-finite values.")
    prices = frame[["open", "high", "low", "close"]]
    if (prices <= 0).any().any():
        raise ValueError("Prices must be positive.")
    if (frame["volume"] < 0).any():
        raise ValueError("Volume cannot be negative.")
    high_ok = frame["high"] >= frame[["open", "close", "low"]].max(axis=1)
    low_ok = frame["low"] <= frame[["open", "close", "high"]].min(axis=1)
    if not (high_ok & low_ok).all():
        raise ValueError("Inconsistent OHLC values.")
    for c in ("sentiment", "tick_imbalance"):
        if not frame[c].between(-1, 1).all():
            raise ValueError(f"{c} must be between -1 and 1.")
    if (frame["implied_volatility"] <= 0).any():
        raise ValueError("implied_volatility must be positive.")
    return frame


def ticks_to_daily_imbalance(ticks: pd.DataFrame) -> pd.Series:
    """Convert a tick file (timestamp, price, size) into daily signed-volume imbalance.

    Upticks count as positive, downticks as negative, unchanged ticks as zero.
    Zero-tick volume still counts in the denominator. Timestamps are assumed to
    be in the exchange's local time.
    """
    required = {"timestamp", "price", "size"}
    if not required.issubset(ticks.columns):
        raise ValueError("Tick data requires timestamp, price, and size columns.")
    if ticks.empty:
        return pd.Series(dtype=float, name="tick_imbalance")
    ordered = ticks.copy()
    ordered["timestamp"] = pd.to_datetime(ordered["timestamp"], errors="raise")
    ordered = ordered.sort_values("timestamp", kind="stable")
    price = pd.to_numeric(ordered["price"], errors="raise")
    size = pd.to_numeric(ordered["size"], errors="raise")
    if (
        ordered["timestamp"].isna().any()
        or not np.isfinite(price).all()
        or not np.isfinite(size).all()
        or (price <= 0).any()
        or (size < 0).any()
    ):
        raise ValueError("Invalid tick data.")
    day = ordered["timestamp"].dt.normalize()
    change = price.groupby(day).diff()
    signed = np.sign(change.fillna(0.0)) * size
    totals = size.groupby(day).sum()
    result = signed.groupby(day).sum().div(totals.where(totals > 0)).fillna(0.0)
    result.index.name = "date"
    result.name = "tick_imbalance"
    return result


@dataclass(frozen=True)
class Event:
    date: pd.Timestamp
    known_on: pd.Timestamp  # When the event schedule became publicly known.
    name: str = ""


@dataclass(frozen=True)
class MarketCalendar:
    holidays: tuple[pd.Timestamp, ...] = ()
    events: tuple[Event, ...] = ()


def load_calendar(
    holidays_path: str | Path | None = None,
    events_path: str | Path | None = None,
) -> MarketCalendar:
    """Load holidays.csv (date) and events.csv (date, known_on, name)."""
    holidays: tuple[pd.Timestamp, ...] = ()
    events: list[Event] = []
    if holidays_path is not None:
        h = pd.read_csv(holidays_path)
        if "date" not in h:
            raise ValueError("Holiday CSV requires a date column.")
        holidays = tuple(pd.Timestamp(x) for x in pd.to_datetime(h["date"], errors="raise"))
        if any(pd.isna(x) for x in holidays):
            raise ValueError("Missing holiday date.")
    if events_path is not None:
        e = pd.read_csv(events_path, dtype={"name": str})
        if not {"date", "known_on"}.issubset(e.columns):
            raise ValueError("Event CSV requires date and known_on columns.")
        for row in e.itertuples(index=False):
            date = pd.Timestamp(row.date)
            known = pd.Timestamp(row.known_on)
            if pd.isna(date) or pd.isna(known):
                raise ValueError("Missing event date.")
            name = getattr(row, "name", "")
            events.append(Event(date, known, "" if pd.isna(name) else str(name)))
    return MarketCalendar(holidays, tuple(events))
