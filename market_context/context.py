"""Market-context provider interface, a SIMULATED provider, and adapters.

A market-context snapshot describes the market backdrop on one date with a
few numbers: overall sentiment (fear/greed), small-cap rotation bias,
institutional positioning and options flow (put/call ratio).

Two consumers, two roles:

* Trade Improver similarity step: the fields are extra COMPARABILITY
  dimensions used only to find historical days whose backdrop resembled
  today's. They are never used to predict how the market will move, and
  proximity to major scheduled events keeps the highest weight.
* Spread scanner: the fields tilt the ranking between bull put and bear
  call spreads through the scanner's existing ``MarketContext``.

The only provider shipped here, :class:`SimulatedMarketContextProvider`,
returns ARTIFICIAL numbers from a seeded hash. They carry no market
information. Every snapshot says so through ``is_simulated``.
"""

from __future__ import annotations

import hashlib
import math
import sys
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Protocol, runtime_checkable

import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.append(str(_ROOT))

from config.loader import load_settings  # noqa: E402

if TYPE_CHECKING:  # pragma: no cover
    from scanner.scanner import MarketContext


@dataclass(frozen=True)
class MarketContextSnapshot:
    """Market backdrop on one date.

    * ``fear_greed``: overall market sentiment, 0-100 (0 = extreme fear,
      50 = neutral, 100 = extreme greed).
    * ``small_cap_rotation``: small-cap vs large-cap rotation bias, -1..+1
      (positive = small caps leading, negative = large caps leading).
    * ``institutional_positioning``: net institutional positioning, -1..+1
      (positive = net long / adding exposure, negative = net short / hedging).
    * ``put_call_ratio``: equity put/call volume ratio, > 0 (around 0.7 is
      typical; higher = more put buying relative to calls).
    * ``is_simulated``: True when the values are artificial.
    * ``source``: short name of the provider that produced the snapshot.
    """

    as_of: date
    fear_greed: float
    small_cap_rotation: float
    institutional_positioning: float
    put_call_ratio: float
    is_simulated: bool
    source: str

    def __post_init__(self) -> None:
        checks = (
            ("fear_greed", self.fear_greed, 0.0, 100.0),
            ("small_cap_rotation", self.small_cap_rotation, -1.0, 1.0),
            ("institutional_positioning", self.institutional_positioning, -1.0, 1.0),
        )
        for name, value, low, high in checks:
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{name} must be in [{low:g}, {high:g}], got {value!r}")
        if not math.isfinite(self.put_call_ratio) or self.put_call_ratio <= 0:
            raise ValueError(f"put_call_ratio must be positive, got {self.put_call_ratio!r}")


@runtime_checkable
class MarketContextProvider(Protocol):
    """Anything that can return a snapshot for a date.

    A real provider added later only needs these three members.
    """

    is_simulated: bool
    source: str

    def snapshot(self, as_of: date) -> MarketContextSnapshot: ...


SIMULATED_CONTEXT_BANNER = """\
################################################################################
#  SIMULATED MARKET CONTEXT - ARTIFICIAL NUMBERS - NOT MARKET DATA              #
#  Fear/greed, small-cap rotation, institutional positioning and put/call       #
#  values here come from a seeded hash, not from any market source.             #
#  They test the wiring only and must not inform a trading decision.            #
################################################################################"""


def _as_date(value: date | datetime | pd.Timestamp | str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return pd.Timestamp(value).date()


class SimulatedMarketContextProvider:
    """Deterministic ARTIFICIAL market context, one snapshot per date.

    Each field is derived from SHA-256 of (seed, date, field name), so the
    same seed and date always give the same snapshot, independent of call
    order or platform. The values are uniform over each field's range and
    unrelated from one day to the next; they are placeholders for a real
    provider, not a model of market behavior.
    """

    is_simulated = True
    source = "simulated"

    def __init__(self, seed: int | None = None) -> None:
        self.seed = int(_CONFIG["simulated_seed"] if seed is None else seed)

    def _unit(self, as_of: date, field: str) -> float:
        key = f"{self.seed}|{as_of.isoformat()}|{field}".encode("ascii")
        digest = hashlib.sha256(key).digest()
        return int.from_bytes(digest[:8], "big") / 2**64

    def snapshot(self, as_of: date) -> MarketContextSnapshot:
        day = _as_date(as_of)
        return MarketContextSnapshot(
            as_of=day,
            fear_greed=round(100.0 * self._unit(day, "fear_greed"), 2),
            small_cap_rotation=round(2.0 * self._unit(day, "small_cap_rotation") - 1.0, 4),
            institutional_positioning=round(
                2.0 * self._unit(day, "institutional_positioning") - 1.0, 4
            ),
            put_call_ratio=round(0.4 + 1.0 * self._unit(day, "put_call_ratio"), 4),
            is_simulated=True,
            source=self.source,
        )

    def series(self, dates: Iterable[date]) -> list[MarketContextSnapshot]:
        """Snapshots for many dates, in the given order (for historical matching)."""
        return [self.snapshot(d) for d in dates]


# --------------------------------------------------------------------------- #
# Scanner adapter
# --------------------------------------------------------------------------- #

# The scanner expresses small-cap relative strength as a fraction and divides
# it by 0.05 in its bias. Mapping rotation r in [-1, 1] to r * 0.05 keeps the
# rotation's contribution inside [-1, 1].
ROTATION_TO_REL_STRENGTH = 0.05
_CONTEXT_NAMES = (
    "ctx_fear_greed",
    "ctx_small_cap_rotation",
    "ctx_institutional_positioning",
    "ctx_put_call_ratio",
)


def load_market_context_config(path=None) -> dict:
    c = load_settings(
        "market_context",
        {
            "simulated_seed": 20261230,
            "rotation_to_rel_strength": 0.05,
            "similarity_weights": {name: 1.0 for name in _CONTEXT_NAMES},
        },
        path,
        bounds={
            "rotation_to_rel_strength": (0, None),
        },
    )
    if any(w <= 0 for w in c["similarity_weights"].values()):
        raise ValueError("market_context: similarity_weights must be positive")
    return c


_CONFIG = load_market_context_config()
ROTATION_TO_REL_STRENGTH = _CONFIG["rotation_to_rel_strength"]


def to_scanner_context(snapshot: MarketContextSnapshot) -> "MarketContext":
    """Convert a snapshot into the scanner's ``MarketContext``.

    ``fear_greed`` -> ``greed_fear`` (same 0-100 scale), ``small_cap_rotation``
    -> ``small_vs_large_rel_strength`` (x 0.05), ``put_call_ratio`` unchanged,
    ``institutional_positioning`` passed through.
    """
    from scanner.scanner import MarketContext

    return MarketContext(
        greed_fear=snapshot.fear_greed,
        small_vs_large_rel_strength=snapshot.small_cap_rotation * ROTATION_TO_REL_STRENGTH,
        put_call_ratio=snapshot.put_call_ratio,
        institutional_positioning=snapshot.institutional_positioning,
    )


# --------------------------------------------------------------------------- #
# Trade Improver similarity adapter
# --------------------------------------------------------------------------- #

CONTEXT_FEATURES: tuple[str, ...] = (
    "ctx_fear_greed",
    "ctx_small_cap_rotation",
    "ctx_institutional_positioning",
    "ctx_put_call_ratio",
)
EVENT_FEATURES: tuple[str, ...] = ("days_to_next_event", "days_since_event")


def attach_context_features(
    data: pd.DataFrame, provider: MarketContextProvider
) -> tuple[pd.DataFrame, bool]:
    """Return a copy of ``data`` with one context column per field, by date.

    ``data`` must have a DatetimeIndex. The second return value is True if any
    attached snapshot is simulated. ``prepare_features`` in the condor use
    case passes these columns through when they are present.
    """
    if not isinstance(data.index, pd.DatetimeIndex):
        raise TypeError("attach_context_features needs a DataFrame with a DatetimeIndex")
    snaps = [provider.snapshot(ts.date()) for ts in data.index]
    out = data.copy()
    out["ctx_fear_greed"] = [s.fear_greed for s in snaps]
    out["ctx_small_cap_rotation"] = [s.small_cap_rotation for s in snaps]
    out["ctx_institutional_positioning"] = [s.institutional_positioning for s in snaps]
    out["ctx_put_call_ratio"] = [s.put_call_ratio for s in snaps]
    simulated = any(s.is_simulated for s in snaps) or bool(getattr(provider, "is_simulated", False))
    return out, simulated


def context_similarity_weights(
    base_weights: dict[str, float], context_weight: float = 1.0
) -> dict[str, float]:
    """Add the context features to similarity weights as comparability dimensions.

    Raises if an event-proximity feature in ``base_weights`` would no longer
    have the strictly highest weight.
    """
    if not math.isfinite(context_weight) or context_weight <= 0:
        raise ValueError("context_weight must be finite and positive")
    weights = dict(base_weights)
    for name in CONTEXT_FEATURES:
        weights[name] = float(context_weight) * float(_CONFIG["similarity_weights"][name])
    events = [weights[e] for e in EVENT_FEATURES if e in weights]
    if events:
        others = [w for k, w in weights.items() if k not in EVENT_FEATURES]
        if others and min(events) <= max(others):
            raise ValueError("Event-proximity features must keep the highest similarity weight")
    return weights
