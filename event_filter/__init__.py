"""Scheduled-event router: classify days and trade windows as AVERAGE or SPECIAL.

Only AVERAGE proceeds in the current pipeline. See README.md in this folder.
"""

from .events import (
    AVERAGE,
    IMPACT_LEVELS,
    SIMULATED_EVENTS_BANNER,
    SPECIAL,
    Classification,
    CsvEventProvider,
    Event,
    EventFilter,
    EventFilterConfig,
    EventProvider,
    FilterResult,
    SimulatedEventProvider,
    SpecialDayPath,
    TradeWindow,
    UnimplementedSpecialDayPath,
    WindowCheck,
    bundled_macro_events,
    candidate_window,
    classify_day,
    classify_window,
    filter_candidates,
    route_windows,
)

__all__ = [
    "AVERAGE", "IMPACT_LEVELS", "SIMULATED_EVENTS_BANNER", "SPECIAL", "Classification",
    "CsvEventProvider", "Event", "EventFilter", "EventFilterConfig", "EventProvider",
    "FilterResult", "SimulatedEventProvider", "SpecialDayPath", "TradeWindow",
    "UnimplementedSpecialDayPath", "WindowCheck", "bundled_macro_events",
    "candidate_window", "classify_day", "classify_window", "filter_candidates",
    "route_windows",
]
