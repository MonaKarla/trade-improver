"""Event model, providers and trade-window filtering for scheduled events.

The owner's principle: behavior near major scheduled events is a different
world, so fit the trade between the major events. This module answers one
question for a trade window [entry, exit/expiration]: does a blocking event
fall inside it (plus optional buffers)?

Events come from a provider: a seeded SIMULATED calendar for testing, or a
CSV file (for example the bundled official FOMC/CPI/Employment Situation
dates in ``event_filter/data/us_macro_events.csv``).
"""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable, Protocol, Sequence, runtime_checkable

import numpy as np

IMPACT_LEVELS: dict[str, int] = {"low": 0, "medium": 1, "high": 2}
MARKET_WIDE_INDEXES = frozenset(
    {"SPX", "^GSPC", "SPY", "XSP", "NDX", "QQQ", "RUT", "IWM", "MDY", "IJR", "IJH", "DIA"}
)

SIMULATED_EVENTS_BANNER = """\
################################################################################
#  SIMULATED EVENT CALENDAR - ARTIFICIAL DATES - NOT A REAL EVENT CALENDAR      #
#  Event dates below are generated from a seeded hash. They test the filter     #
#  wiring only. Use a CSV of official dates for real decisions.                 #
################################################################################"""


def _as_date(value) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def _flag(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {"1", "true", "yes", "y"}


@dataclass(frozen=True)
class Event:
    """One scheduled event.

    * ``type``: FOMC, CPI, NFP (Employment Situation), EARNINGS, ...
    * ``impact``: high, medium or low.
    * ``ticker``: None for market-wide events; a symbol for single-stock events.
    * ``known_on``: date the schedule became known; None = assumed known in advance.
    """

    date: date
    type: str
    impact: str = "high"
    ticker: str | None = None
    source: str = ""
    is_simulated: bool = False
    name: str = ""
    known_on: date | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "date", _as_date(self.date))
        object.__setattr__(self, "type", str(self.type).strip().upper())
        impact = str(self.impact).strip().lower()
        if impact not in IMPACT_LEVELS:
            raise ValueError(f"impact must be one of {sorted(IMPACT_LEVELS)}, got {self.impact!r}")
        object.__setattr__(self, "impact", impact)
        ticker = (self.ticker or "").strip().upper() or None
        object.__setattr__(self, "ticker", ticker)
        if self.known_on is not None and str(self.known_on).strip():
            object.__setattr__(self, "known_on", _as_date(self.known_on))
        else:
            object.__setattr__(self, "known_on", None)

    @property
    def impact_rank(self) -> int:
        return IMPACT_LEVELS[self.impact]

    def label(self) -> str:
        who = f" {self.ticker}" if self.ticker else ""
        return f"{self.type}{who} {self.date.isoformat()} ({self.impact})"

    def applies_to(self, ticker: str | None) -> bool:
        """Market-wide events apply to everything; single-stock events only to their ticker.

        With no ticker given, single-stock events are ignored.
        """
        if self.ticker is None:
            return True
        return ticker is not None and ticker.strip().upper() == self.ticker

    def known_by(self, as_of: date) -> bool:
        return self.known_on is None or self.known_on <= as_of


@runtime_checkable
class EventProvider(Protocol):
    is_simulated: bool
    source: str

    def events(self) -> list[Event]: ...


class CsvEventProvider:
    """Read events from a CSV.

    Required columns: date, type. Optional: impact (default high), ticker,
    source, is_simulated (default false), name, known_on. Extra columns are ignored.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._events: list[Event] = []
        with self.path.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            if reader.fieldnames is None or not {"date", "type"} <= set(reader.fieldnames):
                raise ValueError("Event CSV requires date and type columns.")
            for row in reader:
                self._events.append(
                    Event(
                        date=row["date"],
                        type=row["type"],
                        impact=(row.get("impact") or "high"),
                        ticker=row.get("ticker") or None,
                        source=row.get("source") or self.path.name,
                        is_simulated=_flag(row.get("is_simulated")),
                        name=row.get("name") or "",
                        known_on=(row.get("known_on") or None),
                    )
                )
        self._events.sort(key=lambda e: (e.date, e.type, e.ticker or ""))
        self.is_simulated = any(e.is_simulated for e in self._events)
        self.source = f"csv:{self.path.name}"

    def events(self) -> list[Event]:
        return list(self._events)


def bundled_macro_events() -> CsvEventProvider:
    """Official FOMC, CPI and Employment Situation dates bundled with the repo."""
    return CsvEventProvider(Path(__file__).resolve().parent / "data" / "us_macro_events.csv")


class SimulatedEventProvider:
    """Deterministic ARTIFICIAL event calendar between two dates.

    Roughly mimics the spacing of real schedules (FOMC about every 6 weeks,
    CPI and NFP monthly, single-stock earnings quarterly for the given
    tickers) but the dates come from a seeded hash. Not a real calendar.
    """

    is_simulated = True
    source = "simulated"

    def __init__(
        self,
        start: date = date(2021, 1, 1),
        end: date = date(2027, 12, 31),
        seed: int = 20261230,
        tickers: Sequence[str] = (),
    ) -> None:
        self.start = _as_date(start)
        self.end = _as_date(end)
        self.seed = int(seed)
        self.tickers = tuple(t.upper() for t in tickers)

    def _offset(self, key: str, span: int) -> int:
        digest = hashlib.sha256(f"{self.seed}|{key}".encode("ascii")).digest()
        return int.from_bytes(digest[:4], "big") % span

    @staticmethod
    def _weekday(d: date) -> date:
        while d.weekday() >= 5:
            d += timedelta(days=1)
        return d

    def events(self) -> list[Event]:
        out: list[Event] = []
        d = self.start + timedelta(days=self._offset("fomc0", 42))
        while d <= self.end:
            day = self._weekday(d + timedelta(days=self._offset(f"fomc|{d}", 5)))
            if day <= self.end:
                out.append(Event(day, "FOMC", "high", None, self.source, True, "simulated FOMC"))
            d += timedelta(days=42)
        y, m = self.start.year, self.start.month
        while date(y, m, 1) <= self.end:
            for typ, base in (("NFP", 2), ("CPI", 9)):
                day = self._weekday(
                    date(y, m, base) + timedelta(days=self._offset(f"{typ}|{y}-{m}", 5))
                )
                if self.start <= day <= self.end:
                    out.append(Event(day, typ, "high", None, self.source, True, f"simulated {typ}"))
            m += 1
            if m == 13:
                y, m = y + 1, 1
        for t in self.tickers:
            y, m = self.start.year, self.start.month
            shift = self._offset(f"earn|{t}", 3)
            while date(y, m, 1) <= self.end:
                if (m - 1) % 3 == shift:
                    day = self._weekday(
                        date(y, m, 12) + timedelta(days=self._offset(f"earn|{t}|{y}-{m}", 10))
                    )
                    if self.start <= day <= self.end:
                        out.append(
                            Event(day, "EARNINGS", "high", t, self.source, True,
                                  f"simulated earnings {t}")
                        )
                m += 1
                if m == 13:
                    y, m = y + 1, 1
        out.sort(key=lambda e: (e.date, e.type, e.ticker or ""))
        return out


# --------------------------------------------------------------------------- #
# Filtering
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class TradeWindow:
    """A candidate trade: entry date through exit or expiration."""

    entry: date
    end: date
    ticker: str | None = None
    label: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "entry", _as_date(self.entry))
        object.__setattr__(self, "end", _as_date(self.end))
        if self.end < self.entry:
            raise ValueError("Trade window end is before entry.")


@dataclass(frozen=True)
class EventFilterConfig:
    """Which events make a day or trade window SPECIAL.

    A window is SPECIAL when a major event falls inside the checked horizon,
    widened by the buffers; otherwise it is AVERAGE. Only AVERAGE proceeds in
    the current pipeline.

    Default code values (named presets are in config/event_filter.json):
    every event at or above ``min_impact="high"`` is major
    (``block_types=None``), checked over the full window from entry to
    exit/expiration (``horizon="full"``).

    * ``block_types``: event types counted as major; None = all types.
    * ``warn_types``: types reported on AVERAGE windows but not excluding them.
    * ``horizon``: ``"full"`` (entry..exit/expiration) or ``"entry"`` (only the
      entry neighborhood, entry..entry + ``entry_window_days``).
    * ``entry_window_days``: calendar days after entry for ``horizon="entry"``.
    """

    block_types: tuple[str, ...] | None = None
    warn_types: tuple[str, ...] = ()
    min_impact: str = "high"
    buffer_before_days: int = 0   # calendar days added before entry
    buffer_after_days: int = 0    # calendar days added after the horizon end
    horizon: str = "full"
    entry_window_days: int = 5
    holding_trading_days: int = 9

    def __post_init__(self) -> None:
        if self.min_impact not in IMPACT_LEVELS:
            raise ValueError(f"min_impact must be one of {sorted(IMPACT_LEVELS)}")
        if self.buffer_before_days < 0 or self.buffer_after_days < 0:
            raise ValueError("buffers must be >= 0")
        if self.horizon not in ("full", "entry", "day", "holding"):
            raise ValueError('horizon must be "full", "entry", "day" or "holding"')
        if self.holding_trading_days < 0:
            raise ValueError("holding_trading_days must be >= 0")
        if self.entry_window_days < 0:
            raise ValueError("entry_window_days must be >= 0")

    @classmethod
    def block_all_high(cls, **kw) -> "EventFilterConfig":
        """Alias of the strict default: every high-impact event is major."""
        return cls(block_types=None, warn_types=(), min_impact="high", **kw)

    @classmethod
    def fomc_earnings_only(cls, **kw) -> "EventFilterConfig":
        """Looser, explicit option: only FOMC and earnings are major; CPI/NFP warn."""
        return cls(block_types=("FOMC", "EARNINGS"), warn_types=("CPI", "NFP"), **kw)


@dataclass(frozen=True)
class WindowCheck:
    window: TradeWindow
    blocked: bool
    blocking_events: tuple[Event, ...] = ()
    warnings: tuple[Event, ...] = ()


@dataclass
class FilterResult:
    kept: list[WindowCheck] = field(default_factory=list)
    rejected: list[WindowCheck] = field(default_factory=list)

    @property
    def removed(self) -> int:
        return len(self.rejected)


class EventFilter:
    def __init__(
        self,
        events: Iterable[Event],
        config: EventFilterConfig | None = None,
        *,
        mode: str | None = None,
    ) -> None:
        if config is not None and mode is not None:
            raise ValueError("Pass either config or mode, not both.")
        self.events = sorted(events, key=lambda e: (e.date, e.type, e.ticker or ""))
        self.mode = None
        if mode is not None:
            from .modes import get_mode
            definition = get_mode(mode)
            self.mode = definition.name
            config = definition.config
        if config is None:
            # Mode-less filters keep the legacy day classification, using the
            # settings of the fallback mode from the configuration file.
            from .modes import get_mode
            config = get_mode().config
        self.config = config

    def _relevant(self, ticker: str | None, as_of: date | None) -> list[Event]:
        floor = IMPACT_LEVELS[self.config.min_impact]
        return [
            e for e in self.events
            if e.impact_rank >= floor
            and e.applies_to(ticker)
            and (as_of is None or e.known_by(as_of))
        ]

    def _blocks(self, e: Event) -> bool:
        bt = self.config.block_types
        return bt is None or e.type in {t.upper() for t in bt}

    def check(self, window: TradeWindow, *, known_as_of: date | None = None) -> WindowCheck:
        """Check one window. Only events known by ``known_as_of`` (default: entry) count."""
        as_of = window.entry if known_as_of is None else _as_date(known_as_of)
        lo = window.entry - timedelta(days=self.config.buffer_before_days)
        if self.config.horizon == "entry":
            end = min(window.end, window.entry + timedelta(days=self.config.entry_window_days))
        elif self.config.horizon == "day":
            end = window.entry
        elif self.config.horizon == "holding":
            if self.config.holding_trading_days == 0:
                end = window.entry
            else:
                shifted = np.busday_offset(
                    np.datetime64(window.entry, "D"),
                    self.config.holding_trading_days,
                    roll="forward",
                )
                end = min(window.end, _as_date(shifted))
        else:
            end = window.end
        hi = end + timedelta(days=self.config.buffer_after_days)
        inside = [e for e in self._relevant(window.ticker, as_of) if lo <= e.date <= hi]
        blocking = tuple(e for e in inside if self._blocks(e))
        warn_set = {t.upper() for t in self.config.warn_types}
        warnings = tuple(e for e in inside if not self._blocks(e) and e.type in warn_set)
        return WindowCheck(window, bool(blocking), blocking, warnings)

    def filter(self, windows: Iterable[TradeWindow]) -> FilterResult:
        result = FilterResult()
        for w in windows:
            c = self.check(w)
            (result.rejected if c.blocked else result.kept).append(c)
        return result

    def next_blocking_event(
        self, after: date, ticker: str | None = None, *, inclusive: bool = False
    ) -> Event | None:
        after = _as_date(after)
        for e in self._relevant(ticker, after):
            if self._blocks(e) and (e.date >= after if inclusive else e.date > after):
                return e
        return None

    def latest_end_before_next_event(
        self,
        entry: date,
        ticker: str | None = None,
        expirations: Sequence[date] | None = None,
    ) -> tuple[date | None, Event | None]:
        """Latest end date that finishes before the next blocking event.

        Returns (latest_end, next_blocking_event). With ``expirations``, the
        latest listed expiration strictly before that event (minus the
        after-buffer) and on or after entry. Without, the calendar day before
        the event, less the after-buffer. (None, None) if no later blocking
        event is known; (None, event) if nothing fits.
        """
        entry = _as_date(entry)
        nxt = self.next_blocking_event(entry, ticker, inclusive=True)
        if nxt is None:
            if expirations:
                return max(_as_date(x) for x in expirations), None
            return None, None
        limit = nxt.date - timedelta(days=1 + self.config.buffer_after_days)
        if expirations is None:
            return (limit if limit >= entry else None), nxt
        fit = [d for d in (_as_date(x) for x in expirations) if entry <= d <= limit]
        return (max(fit) if fit else None), nxt

    def event_distances(
        self,
        dates: Iterable[date],
        ticker: str | None = None,
        *,
        blocking_only: bool = True,
    ) -> list[tuple[int | None, int | None]]:
        """(trading days to next event, trading days since previous event) per date.

        Trading days are weekdays (numpy busday_count), the same convention as
        the condor use case. On an event day, days_since is 0 and days_to_next
        counts to a later event. None = no such event in the calendar.
        By default only blocking event types are counted.
        """
        pool = [e for e in self._relevant(ticker, None) if (self._blocks(e) or not blocking_only)]
        ev = sorted({np.datetime64(e.date, "D") for e in pool})
        out: list[tuple[int | None, int | None]] = []
        for d in dates:
            day = np.datetime64(_as_date(d), "D")
            future = [e for e in ev if e > day]
            past = [e for e in ev if e <= day]
            to_next = int(np.busday_count(day, future[0])) if future else None
            since = int(np.busday_count(past[-1], day)) if past else None
            out.append((to_next, since))
        return out


# --------------------------------------------------------------------------- #
# Scanner adapter
# --------------------------------------------------------------------------- #


def candidate_window(candidate, as_of: date) -> TradeWindow:
    """Scanner SpreadCandidate -> TradeWindow from the scan date to expiration."""
    ticker = None if candidate.underlying.upper() in MARKET_WIDE_INDEXES else candidate.underlying
    label = (
        f"{candidate.spread_type} {candidate.underlying} "
        f"{candidate.short_strike:g}/{candidate.long_strike:g} {candidate.expiration.isoformat()}"
    )
    return TradeWindow(as_of, candidate.expiration, ticker, label)


def filter_candidates(
    candidates: Sequence, as_of: date, event_filter: EventFilter
) -> tuple[list, list[tuple[object, WindowCheck]]]:
    """Split scanner candidates into (kept, [(candidate, check) for rejected])."""
    kept, rejected = [], []
    for c in candidates:
        chk = event_filter.check(candidate_window(c, as_of))
        if chk.blocked:
            rejected.append((c, chk))
        else:
            kept.append(c)
    return kept, rejected


# --------------------------------------------------------------------------- #
# AVERAGE / SPECIAL routing
# --------------------------------------------------------------------------- #

AVERAGE = "average"
SPECIAL = "special"
# Trade-window length assumed for a day when only the day is given.
EXPIRATION_CALENDAR_DAYS = 35


@dataclass(frozen=True)
class Classification:
    """AVERAGE or SPECIAL, with the major events that made it SPECIAL."""

    window: TradeWindow
    day_class: str
    special_events: tuple[Event, ...] = ()
    minor_events: tuple[Event, ...] = ()

    @property
    def is_average(self) -> bool:
        return self.day_class == AVERAGE


@runtime_checkable
class SpecialDayPath(Protocol):
    """Interface for the future special-day path.

    Special days need different parsing and evaluation rules from average
    days. That path is NOT implemented; the current pipeline only handles
    AVERAGE days and windows.
    """

    def handle(self, items: Sequence[Classification]) -> object: ...


class UnimplementedSpecialDayPath:
    """Placeholder: records nothing and raises if asked to evaluate."""

    implemented = False

    def handle(self, items: Sequence[Classification]) -> object:
        raise NotImplementedError(
            "The special-day path is future work: special days need different "
            "parsing and evaluation rules. They are excluded from the current pipeline."
        )


def classify_window(event_filter: EventFilter, window: TradeWindow) -> Classification:
    chk = event_filter.check(window)
    return Classification(
        window,
        SPECIAL if chk.blocked else AVERAGE,
        chk.blocking_events,
        chk.warnings,
    )


def classify_day(
    event_filter: EventFilter, day: date, ticker: str | None = None
) -> Classification:
    """Classify a single day.

    With a named mode, apply that mode to a trade window starting on the day
    and lasting EXPIRATION_CALENDAR_DAYS. With a custom config, classify only
    the day itself plus buffers (previous behavior).
    """
    day = _as_date(day)
    end = day
    if event_filter.mode is not None:
        end = day + timedelta(days=EXPIRATION_CALENDAR_DAYS)
    return classify_window(event_filter, TradeWindow(day, end, ticker, day.isoformat()))


def route_windows(
    event_filter: EventFilter, windows: Iterable[TradeWindow]
) -> tuple[list[Classification], list[Classification]]:
    """Split windows into (average, special). Special ones belong to the future path."""
    average, special = [], []
    for w in windows:
        c = classify_window(event_filter, w)
        (average if c.is_average else special).append(c)
    return average, special
