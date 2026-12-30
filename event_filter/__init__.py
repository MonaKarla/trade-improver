"""Scheduled-event router: classify days and trade windows as AVERAGE or SPECIAL.

Only AVERAGE proceeds in the current pipeline. See README.md in this folder.
"""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.append(str(_ROOT))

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
from .modes import (  # noqa: F401
    ModeDefinition,
    fallback_mode,
    filter_for_mode,
    get_mode,
    list_modes,
    load_modes,
    register_mode,
)

__all__ = [
    "AVERAGE", "IMPACT_LEVELS", "SIMULATED_EVENTS_BANNER", "SPECIAL", "Classification",
    "CsvEventProvider", "Event", "EventFilter", "EventFilterConfig", "EventProvider",
    "FilterResult", "SimulatedEventProvider", "SpecialDayPath", "TradeWindow",
    "UnimplementedSpecialDayPath", "WindowCheck", "bundled_macro_events",
    "candidate_window", "classify_day", "classify_window", "filter_candidates",
    "route_windows", "ModeDefinition", "fallback_mode", "filter_for_mode",
    "get_mode", "list_modes", "load_modes", "register_mode",
]
