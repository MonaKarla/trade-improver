"""Cboe volatility-index surface loader and DTE interpolation.

Builds a point-in-time implied-volatility surface for SPX options from real
Cboe daily volatility indices already stored under data/historical/:

* VIX9D (9-day ATM implied volatility)
* VIX (30-day ATM implied volatility)
* VIX3M (93-day ATM implied volatility)
* SKEW (30-day tail-skewness index)

All alignment uses only observations on or before each trading day (no
look-ahead). This remains a modeled option surface rather than observed
historical option quotes.
"""

from __future__ import annotations

import math

import pandas as pd

from .feeder import resolve_path
from .volatility import align_volatility, load_volatility

# Official Cboe index target tenors in calendar days.
TENOR_VIX9D = 9.0
TENOR_VIX = 30.0
TENOR_VIX3M = 93.0

SURFACE_COLUMNS = ("cboe_vix9d", "cboe_vix", "cboe_vix3m", "cboe_skew")

DEFAULT_VOLATILITY_PATHS = {
    "VIX": "data/historical/cboe_VIX_History.csv",
    "VIX9D": "data/historical/cboe_VIX9D_History.csv",
    "VIX3M": "data/historical/cboe_VIX3M_History.csv",
    "SKEW": "data/historical/cboe_SKEW_History.csv",
}


def interpolate_atm_iv(
    dte_days: float,
    vix9d: float,
    vix: float,
    vix3m: float,
) -> float:
    """Interpolate annualized ATM IV (decimal) by DTE from VIX9D, VIX and VIX3M.

    Uses linear interpolation in total variance (sigma^2 * T) between the
    official Cboe tenors of 9, 30 and 93 calendar days. Tenors at or below
    9 days clamp to VIX9D; tenors at or above 93 days clamp to VIX3M.
    Inputs vix9d, vix, vix3m are in index points (e.g. 18.5 = 18.5%).
    """
    for name, val in (("vix9d", vix9d), ("vix", vix), ("vix3m", vix3m)):
        if not math.isfinite(val) or val <= 0:
            raise ValueError(f"{name} must be finite and positive, got {val!r}")
    if not math.isfinite(dte_days) or dte_days < 0:
        raise ValueError(f"dte_days must be finite and non-negative, got {dte_days!r}")

    s9 = vix9d / 100.0
    s30 = vix / 100.0
    s93 = vix3m / 100.0

    if dte_days <= TENOR_VIX9D:
        return s9
    if dte_days >= TENOR_VIX3M:
        return s93

    if dte_days <= TENOR_VIX:
        t0, t1, v0, v1 = TENOR_VIX9D, TENOR_VIX, s9, s30
    else:
        t0, t1, v0, v1 = TENOR_VIX, TENOR_VIX3M, s30, s93

    w0 = (v0 * v0) * t0
    w1 = (v1 * v1) * t1
    alpha = (dte_days - t0) / (t1 - t0)
    total_var = w0 + alpha * (w1 - w0)
    return math.sqrt(max(total_var, 1e-12) / dte_days)


def attach_vol_surface(
    data: pd.DataFrame,
    *,
    paths: dict[str, str] | None = None,
    missing_data: str = "forward_fill",
    max_fill_calendar_days: int = 5,
) -> tuple[pd.DataFrame, dict]:
    """Attach point-in-time Cboe volatility surface columns to an OHLCV DataFrame.

    Adds cboe_vix9d, cboe_vix, cboe_vix3m, and cboe_skew (in
    index points) aligned strictly on or before each date, and sets
    implied_volatility to cboe_vix / 100.0 where available.
    """
    if not isinstance(data.index, pd.DatetimeIndex):
        raise TypeError("attach_vol_surface requires a DataFrame with a DatetimeIndex.")
    vol_paths = dict(DEFAULT_VOLATILITY_PATHS) if paths is None else dict(paths)
    out = data.copy()
    coverage: dict[str, dict] = {}
    col_map = {
        "VIX9D": "cboe_vix9d",
        "VIX": "cboe_vix",
        "VIX3M": "cboe_vix3m",
        "SKEW": "cboe_skew",
    }
    for symbol, col in col_map.items():
        path = resolve_path(vol_paths[symbol])
        series = load_volatility(path, symbol)
        aligned, info = align_volatility(
            data.index,
            series,
            missing_data=missing_data,
            max_fill_calendar_days=max_fill_calendar_days,
        )
        out[col] = aligned.to_numpy(dtype=float)
        coverage[symbol] = {"path": str(vol_paths[symbol]), **info}
    out["implied_volatility"] = out["cboe_vix"] / 100.0
    return out, coverage
