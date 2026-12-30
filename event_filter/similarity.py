"""Event-similarity criteria for analogue matching, among AVERAGE days only.

The existing similarity step already weights ``days_to_next_event`` and
``days_since_event`` most heavily (see ``condor_usecase.event_distances`` and
the feasibility weights). This module extends that idea with a separate,
explicit 0-1 event-similarity score and a per-criterion breakdown; it does not
replace the existing distance.

Scope: only AVERAGE days (see the AVERAGE/SPECIAL routing). Days or windows
that are SPECIAL are excluded before scoring, so no criterion compares
high-impact events inside the window; that belongs to the future special-day
path.

Criteria (each a similarity in [0, 1], higher = more alike):

1. ``regime``: both days AVERAGE under the same exclusion rule. A hard gate by
   default: if either side is SPECIAL the score is 0.
2. ``nearest_event_type``: the type of the nearest major event (previous or
   next) is the same.
3. ``phase``: same side of the nearest major event (before vs after), and
   close trading-day distance to it (similarity decays with the distance gap).
4. ``impact``: the nearest major event has the same impact level.
5. ``minor_density``: similar count of minor (below ``min_impact``) events
   inside the trade window.

The weights are INITIAL ASSUMPTIONS to be validated, not fitted values.

Point-in-time rule: only information known at the entry date may be used.
Scheduled event dates are known in advance and are fine; an event with
``known_on`` after the entry date is ignored. Realized outcomes or surprises
of future events are never used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .events import (
    IMPACT_LEVELS,
    Event,
    EventFilter,
    _as_date,
    classify_day,
)
from config.loader import load_settings, require

from .modes import select_mode

# Code fallbacks; active defaults come from config/event_similarity.json.
_SIMILARITY_DEFAULTS = {
    "weights": {
        "nearest_event_type": 1.0,
        "phase": 2.0,
        "impact": 0.5,
        "minor_density": 0.5,
    },
    "phase_scale_days": 5.0,
    "density_scale": 2.0,
    "hard_regime_gate": True,
    "window_calendar_days": 35,
}


def _load_similarity_config(path=None) -> dict:
    def validate(c):
        require(c["phase_scale_days"] > 0 and c["density_scale"] > 0,
                "Similarity scales must be positive.")
        require(sum(c["weights"].values()) > 0,
                "At least one similarity weight must be positive.")

    return load_settings(
        "event_similarity",
        _SIMILARITY_DEFAULTS,
        path,
        bounds={
            "weights": (0, None),
            "phase_scale_days": (0, None),
            "density_scale": (0, None),
            "window_calendar_days": (0, None),
        },
        validate=validate,
    )


_SIMILARITY_CONFIG = _load_similarity_config()
DEFAULT_WEIGHTS: dict[str, float] = dict(_SIMILARITY_CONFIG["weights"])


@dataclass(frozen=True)
class EventSimilarityConfig:
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    phase_scale_days: float = _SIMILARITY_CONFIG["phase_scale_days"]
    density_scale: float = _SIMILARITY_CONFIG["density_scale"]
    hard_regime_gate: bool = _SIMILARITY_CONFIG["hard_regime_gate"]
    window_calendar_days: int = _SIMILARITY_CONFIG["window_calendar_days"]

    @classmethod
    def from_config(cls, path=None) -> "EventSimilarityConfig":
        return cls(**_load_similarity_config(path))


@dataclass(frozen=True)
class EventProfile:
    day: date
    is_average: bool
    nearest_type: str | None
    nearest_impact: str | None
    phase: str | None                 # "before" (next event nearer) or "after"
    distance: int | None              # trading days to the nearest major event
    days_to_next: int | None
    days_since: int | None
    minor_count: int


def _trading_days(a: date, b: date) -> int:
    return int(np.busday_count(np.datetime64(a, "D"), np.datetime64(b, "D")))


def event_profile(
    day: date,
    events: Sequence[Event],
    event_filter: EventFilter,
    config: EventSimilarityConfig | None = None,
    ticker: str | None = None,
    *,
    mode: str | None = None,
) -> EventProfile:
    """Describe one day's event setting using only events known by ``day``."""
    cfg = config or EventSimilarityConfig()
    event_filter = select_mode(event_filter, mode)
    day = _as_date(day)
    end = day + timedelta(days=cfg.window_calendar_days)
    # A named mode gates on the same trade window as the pipeline. Without a
    # mode, keep the previous day-only gate.
    is_average = classify_day(event_filter, day, ticker).is_average

    known = [e for e in events if e.applies_to(ticker) and e.known_by(day)]
    floor = IMPACT_LEVELS[event_filter.config.min_impact]
    major = [e for e in known if e.impact_rank >= floor and event_filter._blocks(e)]
    prev = max((e for e in major if e.date <= day), key=lambda e: e.date, default=None)
    nxt = min((e for e in major if e.date > day), key=lambda e: e.date, default=None)
    since = _trading_days(prev.date, day) if prev else None
    to_next = _trading_days(day, nxt.date) if nxt else None

    nearest = None
    phase = None
    distance = None
    if prev is not None and (nxt is None or since <= to_next):
        nearest, phase, distance = prev, "after", since
    elif nxt is not None:
        nearest, phase, distance = nxt, "before", to_next

    minor_count = sum(1 for e in known if e.impact_rank < floor and day <= e.date <= end)
    return EventProfile(
        day=day,
        is_average=is_average,
        nearest_type=nearest.type if nearest else None,
        nearest_impact=nearest.impact if nearest else None,
        phase=phase,
        distance=distance,
        days_to_next=to_next,
        days_since=since,
        minor_count=minor_count,
    )


def _decay(gap: float, scale: float) -> float:
    return 1.0 / (1.0 + abs(gap) / scale)


def event_similarity(
    a: EventProfile, b: EventProfile, config: EventSimilarityConfig | None = None
) -> tuple[float, dict[str, float]]:
    """Return (score in [0, 1], per-criterion breakdown)."""
    cfg = config or EventSimilarityConfig()
    breakdown: dict[str, float] = {}
    both_average = a.is_average and b.is_average
    breakdown["regime"] = 1.0 if both_average else 0.0
    if not both_average and cfg.hard_regime_gate:
        for k in cfg.weights:
            breakdown[k] = 0.0
        return 0.0, breakdown

    breakdown["nearest_event_type"] = (
        1.0 if a.nearest_type is not None and a.nearest_type == b.nearest_type else 0.0
    )
    if a.phase is not None and a.phase == b.phase and a.distance is not None and b.distance is not None:
        breakdown["phase"] = _decay(a.distance - b.distance, cfg.phase_scale_days)
    else:
        breakdown["phase"] = 0.0
    breakdown["impact"] = (
        1.0 if a.nearest_impact is not None and a.nearest_impact == b.nearest_impact else 0.0
    )
    breakdown["minor_density"] = _decay(a.minor_count - b.minor_count, cfg.density_scale)

    total_w = sum(cfg.weights.values())
    score = sum(cfg.weights[k] * breakdown[k] for k in cfg.weights) / total_w if total_w else 0.0
    if not both_average:
        score *= 0.0 if cfg.hard_regime_gate else 0.5
    return float(score), breakdown


def rerank_by_event_similarity(
    index: pd.DatetimeIndex,
    today: int,
    analogues: Iterable[int],
    events: Sequence[Event],
    event_filter: EventFilter,
    config: EventSimilarityConfig | None = None,
    ticker: str | None = None,
    *,
    mode: str | None = None,
) -> list[tuple[int, float, dict[str, float]]]:
    """Score analogue days against ``today`` by event similarity, best first.

    Opt-in helper for the similarity step. SPECIAL analogues are dropped when
    the hard regime gate is on; if ``today`` itself is SPECIAL, nothing is
    returned, because today then belongs to the future special-day path.
    Ties keep the original order.
    """
    cfg = config or EventSimilarityConfig()
    event_filter = select_mode(event_filter, mode)
    index = pd.DatetimeIndex(index)
    events = list(events)
    target = event_profile(index[today], events, event_filter, cfg, ticker)
    if not target.is_average and cfg.hard_regime_gate:
        return []
    scored = []
    for i in analogues:
        prof = event_profile(index[int(i)], events, event_filter, cfg, ticker)
        if not prof.is_average and cfg.hard_regime_gate:
            continue
        score, breakdown = event_similarity(target, prof, cfg)
        scored.append((int(i), score, breakdown))
    scored.sort(key=lambda x: -x[1])
    return scored
