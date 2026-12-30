"""DESCRIPTIVE event-day moves from real daily closes. Not a forecast.

For each event type, compare the absolute close-to-close percentage move on
event days with the move on days without any listed event. This is the
simplest event-study style comparison (event days vs a baseline); it does not
estimate abnormal returns against a market model and says nothing about
future moves. Use only real historical event dates, never simulated ones.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .events import Event


def event_day_moves(prices: pd.DataFrame | pd.Series, events: Iterable[Event]) -> pd.DataFrame:
    """Return one row per event type plus 'any listed event' and 'no listed event'.

    ``prices`` is a daily close Series or a frame with a ``close`` column and a
    DatetimeIndex. Simulated events raise an error.
    """
    events = list(events)
    if any(e.is_simulated for e in events):
        raise ValueError("event_day_moves needs real historical event dates, not simulated ones")
    close = prices["close"] if isinstance(prices, pd.DataFrame) else prices
    moves = (close.astype(float).pct_change().abs() * 100.0).dropna()
    index = pd.DatetimeIndex(moves.index)
    by_type: dict[str, set] = {}
    for e in events:
        by_type.setdefault(e.type, set()).add(pd.Timestamp(e.date))
    any_event = set().union(*by_type.values()) if by_type else set()
    quiet = ~index.isin(list(any_event))

    rows = []
    for typ in sorted(by_type) + ["ANY"]:
        days = any_event if typ == "ANY" else by_type[typ]
        on = index.isin(list(days))
        rows.append(
            {
                "group": "any listed event" if typ == "ANY" else typ,
                "days": int(on.sum()),
                "mean_abs_move_pct": float(moves[on].mean()) if on.any() else np.nan,
                "median_abs_move_pct": float(np.median(moves[on])) if on.any() else np.nan,
                "baseline_mean_abs_move_pct": float(moves[quiet].mean()),
                "baseline_median_abs_move_pct": float(np.median(moves[quiet])),
            }
        )
    rows.append(
        {
            "group": "no listed event",
            "days": int(quiet.sum()),
            "mean_abs_move_pct": float(moves[quiet].mean()),
            "median_abs_move_pct": float(np.median(moves[quiet])),
            "baseline_mean_abs_move_pct": float(moves[quiet].mean()),
            "baseline_median_abs_move_pct": float(np.median(moves[quiet])),
        }
    )
    return pd.DataFrame(rows)


def load_close_csv(path: str | Path) -> pd.Series:
    frame = pd.read_csv(path, parse_dates=["date"]).set_index("date").sort_index()
    return frame["close"]
