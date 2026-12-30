"""Opt-in hook for the Trade Improver pipeline.

Removes historical candidate days whose trade window contains a blocking
event, so analogue matching only compares trades fitted between the major
events. Nothing calls this unless the caller asks for it.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Iterable, Sequence

import pandas as pd

from .events import (
    AVERAGE,
    EXPIRATION_CALENDAR_DAYS,
    SPECIAL,
    Classification,
    EventFilter,
    TradeWindow,
    WindowCheck,
    _as_date,
    classify_window,
)
from .modes import select_mode


def filter_candidate_days(
    index: pd.DatetimeIndex,
    candidate_days: Iterable[int],
    event_filter: EventFilter,
    *,
    horizon_calendar_days: int | None = None,
    horizon_trading_days: int | None = None,
    ticker: str | None = None,
    mode: str | None = None,
) -> tuple[list[int], list[tuple[int, WindowCheck]]]:
    """Split positional candidate days into (kept, [(day, check) rejected]).

    The window runs from the candidate day's date to that date plus
    ``horizon_calendar_days``, or plus ``horizon_trading_days`` rows of
    ``index`` (the observed trading calendar). Give exactly one horizon.
    """
    event_filter = select_mode(event_filter, mode)
    if event_filter.mode is not None and horizon_calendar_days is None and horizon_trading_days is None:
        horizon_calendar_days = EXPIRATION_CALENDAR_DAYS
    if (horizon_calendar_days is None) == (horizon_trading_days is None):
        raise ValueError("Give exactly one of horizon_calendar_days or horizon_trading_days")
    index = pd.DatetimeIndex(index)
    kept: list[int] = []
    rejected: list[tuple[int, WindowCheck]] = []
    for i in candidate_days:
        entry = _as_date(index[i])
        if horizon_calendar_days is not None:
            end = entry + timedelta(days=horizon_calendar_days)
        else:
            j = min(i + horizon_trading_days, len(index) - 1)
            end = _as_date(index[j])
        chk = event_filter.check(TradeWindow(entry, end, ticker, str(entry)))
        if chk.blocked:
            rejected.append((int(i), chk))
        else:
            kept.append(int(i))
    return kept, rejected


def event_distance_columns(
    index: pd.DatetimeIndex,
    event_filter: EventFilter,
    ticker: str | None = None,
    *,
    blocking_only: bool = True,
    mode: str | None = None,
) -> pd.DataFrame:
    """days_to_next_event / days_since_event from this calendar, for similarity."""
    event_filter = select_mode(event_filter, mode)
    index = pd.DatetimeIndex(index)
    pairs = event_filter.event_distances(list(index), ticker, blocking_only=blocking_only)
    return pd.DataFrame(
        {
            "days_to_next_event": [p[0] for p in pairs],
            "days_since_event": [p[1] for p in pairs],
        },
        index=index,
        dtype=float,
    )


def _window_for_day(index, i, horizon_calendar_days, horizon_trading_days, ticker):
    entry = _as_date(index[i])
    if horizon_calendar_days is not None:
        end = entry + timedelta(days=horizon_calendar_days)
    elif horizon_trading_days is not None:
        j = min(i + horizon_trading_days, len(index) - 1)
        end = _as_date(index[j])
    else:
        end = entry
    return TradeWindow(entry, end, ticker, str(entry))


def classify_days(
    index: pd.DatetimeIndex,
    days: Iterable[int],
    event_filter: EventFilter,
    *,
    horizon_calendar_days: int | None = None,
    horizon_trading_days: int | None = None,
    ticker: str | None = None,
    mode: str | None = None,
) -> list[tuple[int, Classification]]:
    """Classify positional days/candidate days as AVERAGE or SPECIAL.

    With no horizon the day itself is classified (plus buffers). Give at most
    one horizon to classify the trade window starting on that day.
    """
    event_filter = select_mode(event_filter, mode)
    if event_filter.mode is not None and horizon_calendar_days is None and horizon_trading_days is None:
        horizon_calendar_days = EXPIRATION_CALENDAR_DAYS
    if horizon_calendar_days is not None and horizon_trading_days is not None:
        raise ValueError("Give at most one horizon")
    index = pd.DatetimeIndex(index)
    return [
        (int(i), classify_window(
            event_filter,
            _window_for_day(index, i, horizon_calendar_days, horizon_trading_days, ticker),
        ))
        for i in days
    ]


def average_only(
    index: pd.DatetimeIndex,
    days: Iterable[int],
    event_filter: EventFilter,
    **kw,
) -> tuple[list[int], list[tuple[int, Classification]]]:
    """Keep AVERAGE days for the current pipeline; return SPECIAL ones separately.

    Use it for today's candidates and for the historical analogue pool, so
    special days never enter analogue matching.
    """
    kept, special = [], []
    for i, c in classify_days(index, days, event_filter, **kw):
        (kept if c.is_average else special).append(i if c.is_average else (i, c))
    return kept, special
