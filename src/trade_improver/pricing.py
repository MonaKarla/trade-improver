"""Option pricing and Greeks: Cboe VIX-surface pricer (default) and flat realized-vol BS.

HONESTY
-------
There are no observed historical SPX option quotes in this repository.
* vix_surface (default): Black-Scholes (zero rates/dividends) using real
  Cboe daily volatility indices (VIX9D, VIX, VIX3M) linearly interpolated in
  total variance by DTE, plus a SKEW-calibrated quadratic smile, and a
  configurable bid/ask half-spread per leg so fills are not free.
* realized_vol (selectable fallback): flat Black-Scholes using the row's
  implied_volatility column (trailing 20-day realized volatility).

When a DataFrame does not carry the Cboe surface columns (for example the
synthetic sample datasets), vix_surface falls back to implied_volatility.
This remains a modeled option surface, not observed market quotes.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from math import erf, exp, log, pi, sqrt
from typing import Mapping

import numpy as np
import pandas as pd

from config.loader import load_settings, require

from .actions import Leg, Trade
from .vol_surface import (
    DEFAULT_VOLATILITY_PATHS,
    SURFACE_COLUMNS,
    attach_vol_surface,
    interpolate_atm_iv,
    strike_iv,
)
from .volatility import MISSING_MODES

PRICING_MODELS = ("vix_surface", "realized_vol")

_DEFAULTS = {
    "model": "vix_surface",
    "half_spread_per_leg": 0.10,
    "spread_vol_multiplier": 1.0,
    "reference_vol": 0.15,
    "skew_slope_scale": 0.25,
    "smile_curvature": 0.02,
    "min_iv": 0.05,
    "max_iv": 2.0,
    "volatility_paths": dict(DEFAULT_VOLATILITY_PATHS),
    "missing_data": "forward_fill",
    "max_fill_calendar_days": 5,
}


def load_pricing_config(path=None) -> dict:
    def validate(c):
        require(c["model"] in PRICING_MODELS, f"model must be one of {PRICING_MODELS}")
        require(c["reference_vol"] > 0, "reference_vol must be positive")
        require(0 < c["min_iv"] < c["max_iv"], "require 0 < min_iv < max_iv")
        require(c["missing_data"] in MISSING_MODES,
                f"missing_data must be one of {MISSING_MODES}")
        require(c["max_fill_calendar_days"] >= 0, "max_fill_calendar_days must be >= 0")
        for sym in ("VIX", "VIX9D", "VIX3M", "SKEW"):
            require(sym in c["volatility_paths"] and bool(str(c["volatility_paths"][sym]).strip()),
                    f"volatility_paths.{sym} must be non-empty")

    return load_settings(
        "pricing",
        copy.deepcopy(_DEFAULTS),
        path,
        bounds={
            "half_spread_per_leg": (0, None),
            "spread_vol_multiplier": (0, None),
            "reference_vol": (0, None),
            "skew_slope_scale": (0, None),
            "smile_curvature": (0, None),
            "min_iv": (0, None),
            "max_iv": (0, None),
            "max_fill_calendar_days": (0, None),
        },
        validate=validate,
    )


_CONFIG = load_pricing_config()


@dataclass(frozen=True)
class PricingConfig:
    model: str = _CONFIG["model"]
    half_spread_per_leg: float = _CONFIG["half_spread_per_leg"]
    spread_vol_multiplier: float = _CONFIG["spread_vol_multiplier"]
    reference_vol: float = _CONFIG["reference_vol"]
    skew_slope_scale: float = _CONFIG["skew_slope_scale"]
    smile_curvature: float = _CONFIG["smile_curvature"]
    min_iv: float = _CONFIG["min_iv"]
    max_iv: float = _CONFIG["max_iv"]
    volatility_paths: dict[str, str] = field(
        default_factory=lambda: dict(_CONFIG["volatility_paths"])
    )
    missing_data: str = _CONFIG["missing_data"]
    max_fill_calendar_days: int = _CONFIG["max_fill_calendar_days"]

    def __post_init__(self) -> None:
        if self.model not in PRICING_MODELS:
            raise ValueError(f"model must be one of {PRICING_MODELS}")
        if self.half_spread_per_leg < 0:
            raise ValueError("half_spread_per_leg must be >= 0")
        if self.spread_vol_multiplier < 0:
            raise ValueError("spread_vol_multiplier must be >= 0")
        if self.reference_vol <= 0:
            raise ValueError("reference_vol must be positive")
        if self.skew_slope_scale < 0 or self.smile_curvature < 0:
            raise ValueError("skew_slope_scale and smile_curvature must be >= 0")
        if not (0 < self.min_iv < self.max_iv):
            raise ValueError("require 0 < min_iv < max_iv")
        if self.missing_data not in MISSING_MODES:
            raise ValueError(f"missing_data must be one of {MISSING_MODES}")
        if self.max_fill_calendar_days < 0:
            raise ValueError("max_fill_calendar_days must be >= 0")

    @classmethod
    def from_config(cls, path=None) -> "PricingConfig":
        return cls(**load_pricing_config(path))


DEFAULT_PRICING = PricingConfig()


@dataclass(frozen=True)
class Greeks:
    delta: float = 0.0
    gamma: float = 0.0
    theta: float = 0.0  # Per calendar day.
    vega: float = 0.0   # Per one percentage point of volatility.


def _cdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def option_value(
    leg_kind: str, spot: float, strike: float, years: float, volatility: float
) -> tuple[float, Greeks]:
    if years <= 0:
        if leg_kind == "call":
            return max(spot - strike, 0.0), Greeks(delta=float(spot > strike))
        return max(strike - spot, 0.0), Greeks(delta=-float(spot < strike))
    vol_time = volatility * sqrt(years)
    d1 = (log(spot / strike) + 0.5 * volatility**2 * years) / vol_time
    d2 = d1 - vol_time
    pdf = exp(-0.5 * d1**2) / sqrt(2.0 * pi)
    if leg_kind == "call":
        price = spot * _cdf(d1) - strike * _cdf(d2)
        delta = _cdf(d1)
    else:
        price = strike * _cdf(-d2) - spot * _cdf(-d1)
        delta = _cdf(d1) - 1.0
    return price, Greeks(
        delta=delta,
        gamma=pdf / (spot * vol_time),
        theta=-spot * pdf * volatility / (2.0 * sqrt(years)) / 365.0,
        vega=spot * pdf * sqrt(years) / 100.0,
    )


def _has_surface(row: Mapping) -> bool:
    for col in SURFACE_COLUMNS:
        if col not in row:
            return False
        val = row[col]
        if val is None or not np.isfinite(float(val)) or float(val) <= 0:
            return False
    return True


def leg_volatility(
    row: Mapping,
    strike: float,
    dte_days: float,
    config: PricingConfig | None = None,
) -> float:
    """Return annualized implied volatility for one option leg on a given day."""
    cfg = DEFAULT_PRICING if config is None else config
    if cfg.model == "vix_surface" and _has_surface(row):
        atm = interpolate_atm_iv(
            dte_days,
            float(row["cboe_vix9d"]),
            float(row["cboe_vix"]),
            float(row["cboe_vix3m"]),
        )
        return strike_iv(
            atm,
            float(row["close"]),
            strike,
            dte_days,
            float(row["cboe_skew"]),
            skew_slope_scale=cfg.skew_slope_scale,
            smile_curvature=cfg.smile_curvature,
            min_iv=cfg.min_iv,
            max_iv=cfg.max_iv,
        )
    return float(row["implied_volatility"])


def leg_half_spread(atm_vol: float, config: PricingConfig | None = None) -> float:
    """Modeled half bid/ask spread per leg in index points."""
    cfg = DEFAULT_PRICING if config is None else config
    scale = max(1.0, float(atm_vol) / cfg.reference_vol) ** cfg.spread_vol_multiplier
    return cfg.half_spread_per_leg * scale


def prepare_priced_data(
    data: pd.DataFrame,
    features: pd.DataFrame,
    config: PricingConfig | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Attach pricing volatility inputs to OHLCV data according to config.model."""
    cfg = DEFAULT_PRICING if config is None else config
    if cfg.model == "vix_surface":
        return attach_vol_surface(
            data,
            paths=cfg.volatility_paths,
            missing_data=cfg.missing_data,
            max_fill_calendar_days=cfg.max_fill_calendar_days,
        )
    out = data.copy()
    out["implied_volatility"] = features["iv_proxy"].fillna(0.20)
    return out, {}


def mark(
    legs: tuple[Leg, ...],
    expiration: pd.Timestamp,
    date: pd.Timestamp,
    row: pd.Series,
    *,
    config: PricingConfig | None = None,
) -> tuple[float, Greeks]:
    """Return signed position mid value and aggregate Greeks, per share."""
    dte_days = float(max((expiration - date).days, 0))
    years = dte_days / 365.0
    spot = float(row["close"])
    value = delta = gamma = theta = vega = 0.0
    for leg in legs:
        vol = leg_volatility(row, leg.strike, dte_days, config=config)
        p, g = option_value(leg.kind, spot, leg.strike, years, vol)
        q = leg.quantity
        value += q * p
        delta += q * g.delta
        gamma += q * g.gamma
        theta += q * g.theta
        vega += q * g.vega
    return value, Greeks(delta, gamma, theta, vega)


def quote_position(
    legs: tuple[Leg, ...],
    expiration: pd.Timestamp,
    date: pd.Timestamp,
    row: pd.Series,
    *,
    config: PricingConfig | None = None,
) -> tuple[float, float, float]:
    """Return (mid, bid, ask) for the signed position, applying half_spread_per_leg."""
    cfg = DEFAULT_PRICING if config is None else config
    mid, _ = mark(legs, expiration, date, row, config=cfg)
    dte_days = float(max((expiration - date).days, 0))
    atm_vol = (
        interpolate_atm_iv(
            dte_days,
            float(row["cboe_vix9d"]),
            float(row["cboe_vix"]),
            float(row["cboe_vix3m"]),
        )
        if cfg.model == "vix_surface" and _has_surface(row)
        else float(row["implied_volatility"])
    )
    spread = leg_half_spread(atm_vol, cfg) * sum(abs(leg.quantity) for leg in legs)
    return mid, mid - spread, mid + spread


def quote_order(trade: Trade, cash_flow: float) -> Trade:
    """Set a limit to the observed quote for an order with signed cash_flow."""
    from dataclasses import replace

    if cash_flow < 0:
        return replace(trade, side="debit", limit_price=max(-cash_flow, 0.01))
    return replace(trade, side="credit", limit_price=max(cash_flow, 0.01))


def limit_fills(order: Trade, cash_flow: float) -> bool:
    if order.market:
        return True
    if order.side == "debit":
        return -cash_flow <= order.limit_price + 1e-12
    return cash_flow + 1e-12 >= order.limit_price
