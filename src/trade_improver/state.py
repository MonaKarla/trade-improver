"""Build point-in-time state vectors from data available at a decision's close."""

from __future__ import annotations

from math import cos, pi, sin

import numpy as np
import pandas as pd

from .actions import Leg
from .data import MarketCalendar
from .pricing import mark

FEATURE_NAMES = (
    "return_1d",
    "return_5d",
    "volatility_10d",
    "intraday_range",
    "relative_volume",
    "tick_imbalance",
    "implied_volatility",
    "delta",
    "gamma",
    "theta",
    "vega",
    "days_to_expiration",
    "sentiment",
    "weekday_sin",
    "weekday_cos",
    "days_to_holiday",
    "after_holiday",
    "days_to_event",
)
WARMUP = 10


def build_state(
    data: pd.DataFrame,
    index: int,
    legs: tuple[Leg, ...],
    expiration: pd.Timestamp,
    calendar: MarketCalendar | None = None,
) -> np.ndarray:
    """Use only rows through index. No later market row is read."""
    if not 0 <= index < len(data):
        raise IndexError("State index out of range.")
    if index < WARMUP:
        raise ValueError(f"At least {WARMUP} preceding rows are required.")
    calendar = calendar or MarketCalendar()
    history = data.iloc[index - WARMUP : index + 1]
    row = history.iloc[-1]
    date = pd.Timestamp(history.index[-1])
    close = history["close"]

    returns = close.pct_change().iloc[1:]
    average_volume = float(history["volume"].mean())
    relative_volume = float(row["volume"]) / average_volume if average_volume > 0 else 0.0
    _, greeks = mark(legs, expiration, date, row)

    cap = 30
    holiday_days = [
        (h - date).days for h in calendar.holidays if 0 < (h - date).days <= cap
    ]
    previous = pd.Timestamp(history.index[-2])
    after_holiday = any(previous < h < date for h in calendar.holidays)
    event_days = [
        (e.date - date).days
        for e in calendar.events
        if e.known_on <= date and 0 <= (e.date - date).days <= cap
    ]
    angle = 2.0 * pi * date.weekday() / 7.0

    return np.array(
        [
            float(close.iloc[-1] / close.iloc[-2] - 1.0),
            float(close.iloc[-1] / close.iloc[-6] - 1.0),
            float(returns.std(ddof=0)),
            float((row["high"] - row["low"]) / row["close"]),
            relative_volume,
            float(row["tick_imbalance"]),
            float(row["implied_volatility"]),
            greeks.delta,
            greeks.gamma,
            greeks.theta,
            greeks.vega,
            float((expiration - date).days),
            float(row["sentiment"]),
            sin(angle),
            cos(angle),
            float(min(holiday_days, default=cap)),
            float(after_holiday),
            float(min(event_days, default=cap)),
        ],
        dtype=float,
    )
