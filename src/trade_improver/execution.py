"""Execution and fill model for condor entry orders.

HONESTY
-------
There are no historical SPX option quotes or bid/ask data in this repository.
Everything here is an ASSUMPTION layered on the toy Black-Scholes mid prices:
a modeled bid/ask spread, per-contract commissions, and a rule for when a
resting limit order counts as filled. It makes the evaluation less optimistic
than filling every order at the modeled mid; it does not make it real.

Two models:
* ``mid``: the original behavior of condor_usecase.simulate_entry_shift. The
  order is checked once, at the close of the entry day, against the modeled
  mid credit; a fill is booked at that mid; costs are the flat toy
  ``cost_per_leg`` per leg on open and close.
* ``realistic``:
  - Each leg has a modeled half-spread. Opening a condor sells the short legs
    at the bid and buys the wings at the ask, so the credit received is the
    mid credit minus one half-spread per leg contract; closing pays the
    half-spread again. The half-spread grows with volatility:
    half_spread_per_leg * max(1, vol / reference_vol) ** spread_vol_multiplier.
  - Commissions are charged per contract per leg on open and on close and
    converted to per-share units with the contract multiplier (100 for SPX).
  - Market orders (the unchanged seed and shifts that do not change the limit)
    fill at the entry-day close at the executable credit.
  - Limit orders are checked on each daily close of the fill window, which
    starts on the entry day (t + 1 + delay) and lasts ``fill_window_days``
    closes, ending before the common exit at t + DEFAULT_EXIT. On the first
    close a marketable sell limit (executable credit >= limit) fills at the
    executable credit. On later closes a resting sell limit fills only if the
    executable credit trades THROUGH the limit by at least ``trade_through``,
    and is booked at the limit price (no price improvement). An order that
    never fills is cancelled and has P&L 0.
  - ``leg_mode="combo"`` fills all four legs together or none.
    ``leg_mode="independent"`` sends the legs separately ("legging in"). Each
    leg gets a share of the combo limit in proportion to its modeled mid at
    the entry close, and fills on its own under the same rule. If every leg
    fills, the condor is held to the common exit. If only some legs fill, the
    filled legs are closed at the last close of the window, paying the spread
    and commissions, and the result is a partial fill.
  - Only daily closes are available, so a trade-through that happens intraday
    and is gone by the close is not seen. This understates fills of resting
    orders.

Prices are per share (index points), as elsewhere in the project.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from config.loader import load_settings, require

from .actions import Action, Trade, apply_action
from .backtest import DEFAULT_EXIT
from .pricing import PricingConfig, leg_volatility, option_value

MODELS = ("mid", "realistic")
LEG_MODES = ("combo", "independent")

_DEFAULTS = {
    "model": "realistic",
    "half_spread_per_leg": 0.10,
    "spread_vol_multiplier": 1.0,
    "reference_vol": 0.15,
    "commission_per_contract": 0.65,
    "contract_multiplier": 100.0,
    "fill_window_days": 1,
    "trade_through": 0.05,
    "leg_mode": "combo",
}


def load_execution_config(path=None) -> dict:
    def validate(c):
        require(c["model"] in MODELS, f"model must be one of {MODELS}")
        require(c["leg_mode"] in LEG_MODES, f"leg_mode must be one of {LEG_MODES}")
        require(c["contract_multiplier"] > 0, "contract_multiplier must be positive")
        require(c["reference_vol"] > 0, "reference_vol must be positive")

    return load_settings(
        "execution",
        dict(_DEFAULTS),
        path,
        bounds={
            "half_spread_per_leg": (0, None),
            "spread_vol_multiplier": (0, None),
            "reference_vol": (0, None),
            "commission_per_contract": (0, None),
            "contract_multiplier": (0, None),
            "fill_window_days": (1, None),
            "trade_through": (0, None),
        },
        validate=validate,
    )


@dataclass(frozen=True)
class ExecutionConfig:
    model: str = _DEFAULTS["model"]
    half_spread_per_leg: float = _DEFAULTS["half_spread_per_leg"]
    spread_vol_multiplier: float = _DEFAULTS["spread_vol_multiplier"]
    reference_vol: float = _DEFAULTS["reference_vol"]
    commission_per_contract: float = _DEFAULTS["commission_per_contract"]
    contract_multiplier: float = _DEFAULTS["contract_multiplier"]
    fill_window_days: int = _DEFAULTS["fill_window_days"]
    trade_through: float = _DEFAULTS["trade_through"]
    leg_mode: str = _DEFAULTS["leg_mode"]

    def __post_init__(self) -> None:
        if self.model not in MODELS:
            raise ValueError(f"model must be one of {MODELS}")
        if self.leg_mode not in LEG_MODES:
            raise ValueError(f"leg_mode must be one of {LEG_MODES}")
        for name in ("half_spread_per_leg", "spread_vol_multiplier", "commission_per_contract",
                     "trade_through"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative")
        if self.contract_multiplier <= 0 or self.reference_vol <= 0:
            raise ValueError("contract_multiplier and reference_vol must be positive")
        if self.fill_window_days < 1:
            raise ValueError("fill_window_days must be at least 1")

    @classmethod
    def from_config(cls, path=None) -> "ExecutionConfig":
        return cls(**load_execution_config(path))

    @property
    def commission_per_share(self) -> float:
        """Commission per contract, per leg, per side, in per-share units."""
        return self.commission_per_contract / self.contract_multiplier


DEFAULT_EXECUTION = ExecutionConfig.from_config()

FILLED = "filled"
UNFILLED = "unfilled"
PARTIAL = "partial"


@dataclass(frozen=True)
class FillResult:
    pnl: float          # per share; 0.0 when nothing filled
    status: str         # filled, unfilled or partial
    legs_filled: int    # number of leg contracts filled at entry
    legs_total: int
    fill_day: int       # trading-day position of the (last) entry fill, -1 if none
    entry_cash: float   # credit received at entry, after spread, per share

    @property
    def filled(self) -> bool:
        return self.status == FILLED


def half_spread(config: ExecutionConfig, vol: float) -> float:
    scale = max(1.0, float(vol) / config.reference_vol) ** config.spread_vol_multiplier
    return config.half_spread_per_leg * scale


def _leg_mids(
    legs,
    expiration,
    data: pd.DataFrame,
    k: int,
    pricing_config: PricingConfig | None = None,
) -> list[float]:
    row = data.iloc[k]
    dte_days = float(max((expiration - pd.Timestamp(data.index[k])).days, 0))
    years = dte_days / 365.0
    spot = float(row["close"])
    return [
        option_value(
            leg.kind,
            spot,
            leg.strike,
            years,
            leg_volatility(row, leg.strike, dte_days, config=pricing_config),
        )[0]
        for leg in legs
    ]


def _vol(data: pd.DataFrame, k: int) -> float:
    return float(data.iloc[k]["implied_volatility"])


def _contracts(legs) -> int:
    return int(sum(abs(leg.quantity) for leg in legs))


def executable_credit(
    legs,
    expiration,
    data: pd.DataFrame,
    k: int,
    config: ExecutionConfig,
    pricing_config: PricingConfig | None = None,
) -> float:
    """Credit received for selling the combo at the close of day k, after the spread."""
    mids = _leg_mids(legs, expiration, data, k, pricing_config)
    mid_credit = -sum(leg.quantity * m for leg, m in zip(legs, mids))
    return mid_credit - half_spread(config, _vol(data, k)) * _contracts(legs)


def _close_value(
    legs,
    expiration,
    data: pd.DataFrame,
    k: int,
    config: ExecutionConfig,
    pricing_config: PricingConfig | None = None,
) -> float:
    """Cash flow from closing the legs at the close of day k, after the spread."""
    mids = _leg_mids(legs, expiration, data, k, pricing_config)
    value = sum(leg.quantity * m for leg, m in zip(legs, mids))
    return value - half_spread(config, _vol(data, k)) * _contracts(legs)


def _leg_executable(leg, mid: float, hs: float) -> float:
    """Opening price of a leg: a short leg sells at the bid, a long leg buys at the ask."""
    return mid - hs if leg.quantity < 0 else mid + hs


def simulate_realistic_entry(
    data: pd.DataFrame,
    signal,
    action: Action,
    config: ExecutionConfig = DEFAULT_EXECUTION,
    *,
    limit_step: float,
    strike_step: float,
    pricing_config: PricingConfig | None = None,
) -> FillResult:
    """Apply one entry shift under the realistic execution model."""
    if "implied_volatility" not in data.columns:
        raise ValueError("The execution model needs an implied_volatility column.")
    t = signal.day
    seed: Trade = signal.trade
    order = apply_action(seed, action, limit_step=limit_step, strike_step=strike_step)
    if order.side != "credit":
        raise ValueError("The condor execution model supports credit orders only.")
    entry = t + 1 + order.delay
    exit_i = t + DEFAULT_EXIT
    if exit_i >= len(data):
        raise ValueError("Signal lifecycle extends past the end of the data.")
    legs = order.legs
    total = _contracts(legs)
    commission = config.commission_per_share
    last = min(entry + config.fill_window_days - 1, exit_i - 1)

    if order.market:
        credit = executable_credit(legs, seed.expiration, data, entry, config, pricing_config)
        pnl = (credit - commission * total
               + _close_value(legs, seed.expiration, data, exit_i, config, pricing_config) - commission * total)
        return FillResult(float(pnl), FILLED, total, total, entry, float(credit))

    limit = order.limit_price
    if config.leg_mode == "combo":
        for k in range(entry, last + 1):
            credit = executable_credit(legs, seed.expiration, data, k, config, pricing_config)
            if k == entry and credit >= limit - 1e-12:
                price = credit
            elif k > entry and credit >= limit + config.trade_through - 1e-12:
                price = limit
            else:
                continue
            pnl = (price - commission * total
                   + _close_value(legs, seed.expiration, data, exit_i, config) - commission * total)
            return FillResult(float(pnl), FILLED, total, total, k, float(price))
        return FillResult(0.0, UNFILLED, 0, total, -1, 0.0)

    # Independent legs: split the combo limit across legs in proportion to
    # each leg's contribution to the modeled mid credit at the entry close.
    mids0 = _leg_mids(legs, seed.expiration, data, entry, pricing_config)
    contribution = [-leg.quantity * m for leg, m in zip(legs, mids0)]
    weight_sum = sum(abs(c) for c in contribution)
    mid_credit0 = sum(contribution)
    if weight_sum <= 1e-12:
        targets = [limit / len(legs)] * len(legs)
    else:
        targets = [c + (limit - mid_credit0) * abs(c) / weight_sum for c in contribution]
    # Required price per leg: a short leg must sell for at least target / |q|;
    # a long leg must be bought for at most -target / q.
    required = [
        tg / abs(leg.quantity) if leg.quantity < 0 else -tg / leg.quantity
        for leg, tg in zip(legs, targets)
    ]
    fill_price: list[float | None] = [None] * len(legs)
    fill_day = -1
    for k in range(entry, last + 1):
        mids = _leg_mids(legs, seed.expiration, data, k, pricing_config)
        hs = half_spread(config, _vol(data, k))
        for j, leg in enumerate(legs):
            if fill_price[j] is not None:
                continue
            px = _leg_executable(leg, mids[j], hs)
            short = leg.quantity < 0
            marketable = px >= required[j] - 1e-12 if short else px <= required[j] + 1e-12
            through = (px >= required[j] + config.trade_through - 1e-12 if short
                       else px <= required[j] - config.trade_through + 1e-12)
            if k == entry and marketable:
                fill_price[j] = px
            elif k > entry and through:
                fill_price[j] = required[j]
            if fill_price[j] is not None:
                fill_day = k
        if all(p is not None for p in fill_price):
            break

    filled_idx = [j for j, p in enumerate(fill_price) if p is not None]
    n_filled = sum(abs(legs[j].quantity) for j in filled_idx)
    if not filled_idx:
        return FillResult(0.0, UNFILLED, 0, total, -1, 0.0)
    entry_cash = sum(-legs[j].quantity * float(fill_price[j]) for j in filled_idx)
    if len(filled_idx) == len(legs):
        pnl = (entry_cash - commission * n_filled
               + _close_value(legs, seed.expiration, data, exit_i, config) - commission * n_filled)
        return FillResult(float(pnl), FILLED, n_filled, total, fill_day, float(entry_cash))
    part = tuple(legs[j] for j in filled_idx)
    pnl = (entry_cash - commission * n_filled
           + _close_value(part, seed.expiration, data, last, config, pricing_config) - commission * n_filled)
    return FillResult(float(pnl), PARTIAL, n_filled, total, fill_day, float(entry_cash))
