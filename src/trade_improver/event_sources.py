"""Selectable event calendars (none / simulated / real) and optional VIX feature.

* ``none``: the price-only similarity of the original SPX use case.
* ``simulated``: the seeded ARTIFICIAL calendar from event_filter, for wiring
  tests only.
* ``real``: official FOMC decision days and CPI release days from
  data/events/fomc_cpi_2021_2026.csv (see data/events/README.md).

With an event source other than ``none``, the similarity adds trading days to
the next and since the previous FOMC/CPI event. With ``vix_source="fred"`` it
also adds the real VIX daily close from FRED (VIXCLS) as a comparability
feature. Weights are in config/event_sources.json.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from config.loader import load_settings, require

from .condor_usecase import SIMILARITY_FEATURES, event_distances
from .data import Event, MarketCalendar

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

EVENT_SOURCES = ("none", "simulated", "real")
VIX_SOURCES = ("none", "fred")
EVENT_FEATURES = ("days_to_next_event", "days_since_event")


def load_event_sources_config(path=None) -> dict:
    base_weights = {c: 1.0 for c in SIMILARITY_FEATURES}
    base_weights.update({c: 5.0 for c in EVENT_FEATURES})
    base_weights["vix_close"] = 1.0

    def validate(c):
        require(c["event_source"] in EVENT_SOURCES, f"event_source must be one of {EVENT_SOURCES}")
        require(c["vix_source"] in VIX_SOURCES, f"vix_source must be one of {VIX_SOURCES}")
        require(bool(c["event_types"]), "event_types must not be empty")
        require(all(w > 0 for w in c["similarity_weights"].values()),
                "similarity weights must be positive")

    return load_settings(
        "event_sources",
        {
            "event_source": "none",
            "real_events_path": "data/events/fomc_cpi_2021_2026.csv",
            "event_types": ["FOMC", "CPI"],
            "simulated_seed": 20261230,
            "vix_source": "none",
            "vix_path": "data/events/vix_daily_fred.csv",
            "similarity_weights": base_weights,
        },
        path,
        validate=validate,
    )


_CONFIG = load_event_sources_config()


def _resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


@dataclass(frozen=True)
class EventSource:
    name: str
    calendar: MarketCalendar | None
    is_simulated: bool
    description: str
    count: int


def load_event_source(
    name: str | None = None,
    *,
    start=None,
    end=None,
    config: dict | None = None,
) -> EventSource:
    """Return the calendar for ``none``, ``simulated`` or ``real``."""
    cfg = config or _CONFIG
    name = cfg["event_source"] if name is None else name
    if name not in EVENT_SOURCES:
        raise ValueError(f"event_source must be one of {EVENT_SOURCES}, got {name!r}")
    if name == "none":
        return EventSource("none", None, False, "no event calendar (price-only similarity)", 0)
    types = set(cfg["event_types"])
    if name == "real":
        from event_filter.events import CsvEventProvider

        path = _resolve(cfg["real_events_path"])
        provider = CsvEventProvider(path)
        if provider.is_simulated:
            raise ValueError(f"{path} contains simulated events; expected real dates.")
        events = [e for e in provider.events() if e.type in types]
        desc = f"real FOMC/CPI dates from {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}"
    else:
        from event_filter.events import SimulatedEventProvider

        start = pd.Timestamp(start if start is not None else "2021-01-01").date()
        # Extend past the last data day so the days to the next event are
        # defined at the end of the sample.
        end = pd.Timestamp(end if end is not None else "2027-12-31") + pd.DateOffset(years=1)
        end = end.date()
        provider = SimulatedEventProvider(start=start, end=end, seed=cfg["simulated_seed"])
        events = [e for e in provider.events() if e.type in types]
        desc = f"SIMULATED event calendar (seed {cfg['simulated_seed']}), artificial dates"
    # Scheduled macro calendars are published well in advance: treat as known
    # before the first event.
    known = pd.Timestamp("1900-01-01")
    calendar = MarketCalendar(
        events=tuple(Event(pd.Timestamp(e.date), known, e.type) for e in events)
    )
    return EventSource(name, calendar, name == "simulated", desc, len(events))


def load_vix(path: str | None = None) -> pd.Series:
    """Real VIX daily close from a FRED VIXCLS CSV, indexed by date."""
    p = _resolve(path or _CONFIG["vix_path"])
    frame = pd.read_csv(p, na_values=["."])
    if not {"observation_date", "VIXCLS"}.issubset(frame.columns):
        raise ValueError("Expected FRED columns observation_date and VIXCLS.")
    s = pd.Series(
        pd.to_numeric(frame["VIXCLS"], errors="coerce").to_numpy(),
        index=pd.DatetimeIndex(pd.to_datetime(frame["observation_date"])),
        name="vix_close",
    )
    return s.dropna().sort_index()


def vix_feature(index: pd.DatetimeIndex, vix: pd.Series | None = None) -> pd.DataFrame:
    """VIX close on each date; a missing date uses the latest earlier close."""
    vix = load_vix() if vix is None else vix
    aligned = vix.reindex(vix.index.union(index)).ffill().reindex(index)
    return pd.DataFrame({"vix_close": aligned.to_numpy(dtype=float)}, index=index)


def similarity_setup(
    data: pd.DataFrame,
    event_source: str | None = None,
    vix_source: str | None = None,
    *,
    config: dict | None = None,
) -> tuple[dict, MarketCalendar | None, pd.DataFrame | None, list[str]]:
    """Build (run_usecase kwargs, calendar, extra walk-forward features, notes).

    Returns keyword arguments for run_usecase (calendar and similarity_weights)
    and the extra feature columns the walk-forward evaluation must attach.
    """
    cfg = config or _CONFIG
    src = load_event_source(
        event_source, start=data.index[0], end=data.index[-1], config=cfg
    )
    vix_source = cfg["vix_source"] if vix_source is None else vix_source
    if vix_source not in VIX_SOURCES:
        raise ValueError(f"vix_source must be one of {VIX_SOURCES}, got {vix_source!r}")
    notes = [src.description + (f" ({src.count} events)" if src.count else "")]
    weights = {c: cfg["similarity_weights"][c] for c in SIMILARITY_FEATURES}
    extra = None
    calendar = None
    if src.calendar is not None:
        calendar = src.calendar
        for c in EVENT_FEATURES:
            weights[c] = cfg["similarity_weights"][c]
    if vix_source == "fred":
        extra = vix_feature(pd.DatetimeIndex(data.index), load_vix(cfg["vix_path"]))
        weights["vix_close"] = cfg["similarity_weights"]["vix_close"]
        notes.append("real VIX daily close from FRED (VIXCLS)")
    kwargs: dict = {}
    if calendar is not None or extra is not None:
        kwargs["similarity_weights"] = weights
        if calendar is not None:
            kwargs["calendar"] = calendar
        if extra is not None:
            kwargs["extra_features"] = extra
    return kwargs, calendar, extra, notes
