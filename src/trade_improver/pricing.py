"""Toy Black-Scholes pricing and Greeks (zero interest rates and dividends).

This is a stand-in for historical option quotes. Replace it with actual
point-in-time option-chain data before drawing conclusions from a backtest.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import erf, exp, log, pi, sqrt

import pandas as pd

from .actions import Leg, Trade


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


def mark(
    legs: tuple[Leg, ...],
    expiration: pd.Timestamp,
    date: pd.Timestamp,
    row: pd.Series,
) -> tuple[float, Greeks]:
    """Return signed position value and aggregate Greeks, per share."""
    years = max((expiration - date).days, 0) / 365.0
    value = delta = gamma = theta = vega = 0.0
    for leg in legs:
        p, g = option_value(
            leg.kind, float(row["close"]), leg.strike, years, float(row["implied_volatility"])
        )
        q = leg.quantity
        value += q * p
        delta += q * g.delta
        gamma += q * g.gamma
        theta += q * g.theta
        vega += q * g.vega
    return value, Greeks(delta, gamma, theta, vega)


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
