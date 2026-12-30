# SYNTHETIC, illustrative sample data with a DELIBERATELY EMBEDDED pattern.
# Synthetic prices, events, Greeks and greed index. A feasibility demonstration
# of the method only: NOT real market data and NOT a performance claim.
# Planted pattern: between major events (4 trading days after the previous one),
# in a neutral-greed regime, waiting 2 trading days usually improves the modeled
# condor outcome; the edge is not planted near major events or at extreme greed.
"""Generate and load the reproducible synthetic feasibility dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config.loader import load_settings, require

from .condor_usecase import (
    ENRICHED_SIMILARITY_FEATURES,
    build_condor,
    event_distances,
    prepare_features,
)
from .data import Event, MarketCalendar, load_calendar, load_ohlcv
from .pricing import mark

SEED = 7
EVENT_INTERVAL = 16  # business days between synthetic major events
BETWEEN_OFFSET = 4
NEAR_OFFSET = EVENT_INTERVAL - 1  # one business day before the next event
EVENT_NAMES = ("Synthetic CPI", "Synthetic FOMC", "Synthetic earnings report")

def load_synthetic_config(path=None) -> dict:
    return load_settings(
        "synthetic",
        {
            "seed": SEED,
            "event_interval": EVENT_INTERVAL,
            "between_offset": BETWEEN_OFFSET,
            "cycles": 86,
            "similarity_weights": dict(_DEFAULT_SIMILARITY_WEIGHTS),
        },
        path,
        bounds={
            "event_interval": (2, None),
            "between_offset": (0, None),
            "cycles": (1, None),
        },
        validate=_validate_synthetic,
    )


def _validate_synthetic(c):
    require(c["between_offset"] < c["event_interval"],
            "between_offset must be less than event_interval")
    require(all(w > 0 for w in c["similarity_weights"].values()),
            "Similarity weights must be finite and positive.")


# Every weight multiplies one standardized squared distance.
_DEFAULT_SIMILARITY_WEIGHTS = {
    name: (
        100.0 if name in ("days_to_next_event", "days_since_event")
        else 5.0 if name == "greed_index"
        else 0.25 if name in ("delta", "gamma", "theta", "vega")
        else 1.0
    )
    for name in ENRICHED_SIMILARITY_FEATURES
}

_CONFIG = load_synthetic_config()
SEED = _CONFIG["seed"]
EVENT_INTERVAL = _CONFIG["event_interval"]
BETWEEN_OFFSET = _CONFIG["between_offset"]
NEAR_OFFSET = EVENT_INTERVAL - 1
SIMILARITY_WEIGHTS = dict(_CONFIG["similarity_weights"])


PLANTED_PATTERN = (
    "Planted pattern: BETWEEN major events, 4 trading days after an event, with neutral greed "
    "(35-65), the index usually jumps through trading day 3 after the signal and then reverses, "
    "favoring wait_2d; this edge is not planted near major events or at extreme greed/fear."
)

BANNER = """================================================================================
SYNTHETIC DATA - ILLUSTRATIVE FEASIBILITY DEMO WITH A DELIBERATELY EMBEDDED PATTERN
Synthetic prices, synthetic event schedule, synthetic Greeks and synthetic greed index.
This demonstrates the method only. NOT real market data. NOT a performance claim.
================================================================================"""


def _greeks(data: pd.DataFrame) -> pd.DataFrame:
    """Signed aggregate Greeks of the two short legs of each day's proposed condor.

    The condor expires 35 calendar days after observation. Values use only the
    close and trailing volatility available on that day.
    """
    features = prepare_features(data)
    priced = data.copy()
    priced["implied_volatility"] = features["iv_proxy"].fillna(0.20)
    rows = np.full((len(data), 4), np.nan)
    for i in range(49, len(data)):
        signal = build_condor(priced, features, i)
        short_legs = tuple(leg for leg in signal.trade.legs if leg.quantity < 0)
        _, g = mark(short_legs, signal.trade.expiration, pd.Timestamp(data.index[i]), priced.iloc[i])
        rows[i] = (g.delta, g.gamma, g.theta, g.vega)
    return pd.DataFrame(rows, index=data.index, columns=["delta", "gamma", "theta", "vega"])


def generate_feasibility_data(
    seed: int = SEED, cycles: int = _CONFIG["cycles"]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return daily OHLCV with enriched state, and a synthetic major-event schedule.

    Each cycle starts on a major event. Days around an event are noisier than
    the middle of the cycle. The final day falls in the between-event window.
    """
    rng = np.random.default_rng(seed)
    length = EVENT_INTERVAL
    n = cycles * length + BETWEEN_OFFSET + 1
    dates = pd.bdate_range(end="2026-06-30", periods=n)
    extended = pd.bdate_range(dates[0], periods=(cycles + 1) * length + 1)

    event_rows = []
    for k in range(cycles + 2):
        event_rows.append(
            {
                "date": extended[k * length].strftime("%Y-%m-%d"),
                "known_on": dates[0].strftime("%Y-%m-%d"),
                "name": EVENT_NAMES[k % len(EVENT_NAMES)],
            }
        )
    events = pd.DataFrame(event_rows)

    x = np.zeros(n)
    greed = np.zeros(n)
    daily_noise_scale = np.zeros(n)
    noise = 0.0

    for k in range(cycles + 1):
        u = rng.random()
        # Two cycle types. The final cycle is in the target regime.
        if k == cycles:
            kind = 0
        elif u < 0.76:
            kind = 0  # neutral greed, calm
        else:
            kind = 1  # extreme greed/fear, calm
        direction = float(rng.choice([-1.0, 1.0]))
        jump = 0.030 * rng.uniform(0.85, 1.15)
        q = rng.random()

        moves = np.zeros(length)
        if kind == 0 and q < 0.88:
            between = {2: direction * jump * 0.15, 3: direction * jump * 0.85, 5: -direction * jump / 3, 6: -direction * jump / 3, 8: -direction * jump / 3}
        elif kind == 0:
            between = {} if q > 0.95 else {2: direction * jump, 3: -direction * jump}
        else:
            between = {1: direction * jump * 0.8, 2: -direction * jump * 0.4, 3: -direction * jump * 0.4}
        for offset, value in between.items():
            moves[BETWEEN_OFFSET + offset] += value

        # Major event: a jump on the event day, reversed on the next day.
        # A signal on the preceding day therefore enters (unchanged) after it.
        event_direction = float(rng.choice([-1.0, 1.0]))
        event_jump = 0.022 * rng.uniform(0.8, 1.2)
        moves[0] += event_direction * event_jump
        moves[1] -= event_direction * event_jump
        path = np.cumsum(moves)

        if kind == 1:
            center = float(rng.choice([18.0, 84.0])) + rng.normal(0, 3)
        else:
            center = rng.normal(50, 5)

        for phase in range(length):
            i = k * length + phase
            if i >= n:
                break
            near = phase <= 1 or phase >= length - 2
            sigma = 0.0045 * (3.0 if near else 1.0)
            noise = 0.20 * noise + rng.normal(0, sigma)
            x[i] = path[phase] + noise
            greed[i] = np.clip(center + rng.normal(0, 2), 0, 100)
            daily_noise_scale[i] = sigma

    close = np.round(5000.0 * np.exp(x), 2)
    previous = np.r_[close[0], close[:-1]]
    opening = np.round(previous * np.exp(rng.normal(0, 0.001, n)), 2)
    high = np.round(
        np.maximum(opening, close) * (1 + np.abs(rng.normal(0, 0.002, n))), 2
    )
    low = np.round(
        np.minimum(opening, close) * (1 - np.abs(rng.normal(0, 0.002, n))), 2
    )
    high = np.maximum(high, np.maximum(opening, close))
    low = np.minimum(low, np.minimum(opening, close))
    volume = (
        rng.integers(800_000, 1_200_000, n) * np.where(daily_noise_scale > 0.011, 1.5, 1.0)
    ).astype(int)

    data = pd.DataFrame(
        {
            "open": opening,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "greed_index": np.round(greed, 2),
        },
        index=pd.DatetimeIndex(dates, name="date"),
    )
    data = data.join(_greeks(data))
    calendar = MarketCalendar(
        events=tuple(
            Event(pd.Timestamp(r.date), pd.Timestamp(r.known_on), r.name)
            for r in events.itertuples()
        )
    )
    data = data.join(event_distances(pd.DatetimeIndex(data.index), calendar))
    data["data_kind"] = "SYNTHETIC_PLANTED"
    return data, events


def save_feasibility_data(
    data_path: str | Path, events_path: str | Path, seed: int = SEED
) -> None:
    data, events = generate_feasibility_data(seed=seed)
    data_path = Path(data_path)
    events_path = Path(events_path)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    events_path.parent.mkdir(parents=True, exist_ok=True)
    out = data.copy()
    out.index = out.index.strftime("%Y-%m-%d")
    out.to_csv(data_path, index=True, float_format="%.10g")
    events.to_csv(events_path, index=False)


def load_feasibility_data(
    data_path: str | Path, events_path: str | Path
) -> tuple[pd.DataFrame, MarketCalendar]:
    """Load synthetic OHLCV, preserving Greeks and greed, and load its event calendar."""
    data = load_ohlcv(data_path)
    stored = pd.read_csv(data_path, parse_dates=["date"]).set_index("date").sort_index()
    if "data_kind" not in stored or not stored["data_kind"].eq("SYNTHETIC_PLANTED").all():
        raise ValueError("Expected a labeled synthetic feasibility dataset.")
    for col in ("delta", "gamma", "theta", "vega", "greed_index", "days_to_next_event", "days_since_event"):
        data[col] = stored[col].astype(float)
    if not data["greed_index"].between(0, 100).all():
        raise ValueError("greed_index must be between 0 and 100.")
    calendar = load_calendar(events_path=events_path)
    return data, calendar
