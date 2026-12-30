"""Vertical credit-spread scanner (bull put spreads and bear call spreads).

Finds credit verticals to SELL that pass configurable filters: probability of
both legs finishing OTM, net credit, days to expiration, underlying price,
and per-leg liquidity (open interest, volume, bid/ask width). Results are
sized to a target total risk and ranked, with a boost for mini-index ETFs and
an optional tilt from a caller-supplied market context.

Option-chain rows come from a feeder (see ``providers.py`` and
FEEDER_README.md): synthetic chains for testing, or a ThinkorSwim CSV export.

Probability approximation: the probability that the short leg finishes
out-of-the-money at expiration is approximated as ``1 - abs(short_leg_delta)``.
For a European option, abs(delta) is close to the risk-neutral probability of
finishing in-the-money, but it is not the same thing (it is N(d1), while the
ITM probability is N(d2)), and the risk-neutral measure is not the real-world
one. Treat P(OTM) as a rough screen, not a guarantee. For a credit vertical,
"both legs finish OTM" means the short leg finishes OTM, so the short-leg
figure is the one used.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from datetime import date
from typing import Iterable, Sequence

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.append(str(_ROOT))

from config.loader import configure_dataclass, require  # noqa: E402

try:
    from .providers import ChainProvider, ChainRow
except ImportError:  # run as a plain script directory
    from providers import ChainProvider, ChainRow

BULL_PUT = "bull put"
BEAR_CALL = "bear call"

MINI_INDEX_ETFS: tuple[str, ...] = ("IWM", "IJR", "MDY", "IJH", "VTWO", "SCHA", "VB")
DEFAULT_UNIVERSE: tuple[str, ...] = ("IWM", "IJR", "MDY", "XLF", "EEM", "TLT", "XLE")


# --------------------------------------------------------------------------- #
# Configuration and market context
# --------------------------------------------------------------------------- #


def _validate_scan_config(c: dict) -> None:
    require(c["min_dte"] <= c["max_dte"], "min_dte must be <= max_dte")
    require(c["min_underlying_price"] <= c["max_underlying_price"],
            "min_underlying_price must be <= max_underlying_price")
    require(1 <= c["min_contracts"] <= c["max_contracts"],
            "require 1 <= min_contracts <= max_contracts")
    require(c["credit_basis"] in ("natural", "mid"), "credit_basis must be 'natural' or 'mid'")
    require(bool(c["wing_widths"]), "wing_widths must not be empty")
    require(all(w > 0 for w in c["wing_widths"]), "wing_widths must be positive")
    require(bool(c["spread_types"]) and set(c["spread_types"]) <= {BULL_PUT, BEAR_CALL},
            f"spread_types must contain {BULL_PUT!r} and/or {BEAR_CALL!r}")


@configure_dataclass(
    "scanner",
    bounds={
        "min_prob_otm": (0, 1),
        "min_credit": (0, None),
        "min_dte": (0, None),
        "max_dte": (0, None),
        "min_underlying_price": (0, None),
        "max_underlying_price": (0, None),
        "min_open_interest": (0, None),
        "min_volume": (0, None),
        "max_leg_spread_abs": (0, None),
        "max_leg_spread_pct": (0, None),
        "target_total_risk": (0, None),
    },
    nullable={"universe": ("",)},
    validate=_validate_scan_config,
)
@dataclass(frozen=True)
class ScanConfig:
    """Scanner settings. Defaults follow the spread-selling spec."""

    min_prob_otm: float = 0.75          # require P(both legs OTM) >= 0.75
    min_credit: float = 0.60           # net credit must be strictly greater
    min_dte: int = 15
    max_dte: int = 40
    min_underlying_price: float = 80.0
    max_underlying_price: float = 250.0
    wing_widths: tuple[float, ...] = (1.0, 2.0, 2.5, 3.0, 5.0, 10.0)
    credit_basis: str = "natural"      # "natural" = short bid - long ask; "mid" = short mid - long mid
    min_open_interest: int = 500       # per leg
    min_volume: int = 50               # per leg
    max_leg_spread_abs: float = 0.10   # per leg, ask - bid, dollars
    max_leg_spread_pct: float = 0.10   # per leg, (ask - bid) / mid; passes if either limit holds
    target_total_risk: float = 4000.0
    min_contracts: int = 3
    max_contracts: int = 4
    universe: tuple[str, ...] | None = None   # None = every underlying in the chain
    mini_index_etfs: tuple[str, ...] = MINI_INDEX_ETFS
    mini_index_boost: float = 0.05     # added to the ranking score of mini-index ETFs
    context_tilt_weight: float = 0.05  # max score shift from MarketContext
    spread_types: tuple[str, ...] = (BULL_PUT, BEAR_CALL)


@dataclass(frozen=True)
class MarketContext:
    """Optional market backdrop that tilts bull-put vs bear-call preference.

    Every field is optional and must be supplied by the caller from a real
    source; the scanner never invents these values. ``None`` = neutral.

    * ``greed_fear``: 0-100 sentiment index (50 neutral, higher = greed).
    * ``small_vs_large_rel_strength``: small-cap vs large-cap relative
      strength as a fraction (e.g. +0.03 = small caps ahead by 3%).
    * ``put_call_ratio``: equity put/call ratio (about 0.7 typical; higher =
      more bearish hedging).
    * ``institutional_positioning``: net institutional positioning, -1..+1
      (positive = net long / adding exposure).
    """

    greed_fear: float | None = None
    small_vs_large_rel_strength: float | None = None
    put_call_ratio: float | None = None
    institutional_positioning: float | None = None

    def bias(self) -> float:
        """Directional bias in [-1, 1]; positive = bullish (favors bull puts)."""
        parts: list[float] = []
        if self.greed_fear is not None:
            parts.append((self.greed_fear - 50.0) / 50.0)
        if self.small_vs_large_rel_strength is not None:
            parts.append(self.small_vs_large_rel_strength / 0.05)
        if self.put_call_ratio is not None:
            parts.append((0.7 - self.put_call_ratio) / 0.3)
        if self.institutional_positioning is not None:
            parts.append(self.institutional_positioning)
        if not parts:
            return 0.0
        return max(-1.0, min(1.0, sum(parts) / len(parts)))


@dataclass(frozen=True)
class SpreadCandidate:
    spread_type: str
    underlying: str
    underlying_price: float
    expiration: date
    dte: int
    short_strike: float
    long_strike: float
    width: float
    net_credit: float
    mid_credit: float
    natural_credit: float
    max_risk_per_spread: float
    prob_otm: float
    short_delta: float
    raw_contracts: int
    contracts: int
    total_risk: float
    min_open_interest: int
    min_volume: int
    max_leg_spread: float
    liquidity_score: float
    is_mini_index: bool
    score: float = 0.0


# --------------------------------------------------------------------------- #
# Scan logic
# --------------------------------------------------------------------------- #


def _leg_liquid(row: ChainRow, cfg: ScanConfig) -> bool:
    if row.open_interest < cfg.min_open_interest or row.volume < cfg.min_volume:
        return False
    # A quote counts as tight if it is within the absolute limit OR within the
    # percentage-of-mid limit. Cheap protective wings often have a one- or
    # two-tick market that is wide in percent but tight in dollars.
    spread = row.ask - row.bid
    tight_abs = spread <= cfg.max_leg_spread_abs + 1e-9
    tight_pct = row.mid > 0 and spread / row.mid <= cfg.max_leg_spread_pct + 1e-9
    return tight_abs or tight_pct


def size_position(max_risk_per_spread: float, cfg: ScanConfig) -> tuple[int, int, float]:
    """Return (raw_contracts, clamped_contracts, total_risk_at_clamped_count)."""
    if max_risk_per_spread <= 0:
        raise ValueError("max risk per spread must be positive")
    raw = int(round(cfg.target_total_risk / max_risk_per_spread))
    clamped = max(cfg.min_contracts, min(cfg.max_contracts, raw))
    return raw, clamped, round(clamped * max_risk_per_spread, 2)


def _liquidity_score(a: ChainRow, b: ChainRow) -> float:
    oi = min(a.open_interest, b.open_interest)
    vol = min(a.volume, b.volume)
    rel = max(
        (a.ask - a.bid) / a.mid if a.mid > 0 else 1.0,
        (b.ask - b.bid) / b.mid if b.mid > 0 else 1.0,
    )
    depth = math.log10(1 + oi) + math.log10(1 + vol)  # roughly 0..10
    return depth / 10.0 - rel


def find_spreads(rows: Iterable[ChainRow], cfg: ScanConfig | None = None) -> list[SpreadCandidate]:
    """Build and filter every bull put and bear call vertical in ``rows``."""
    cfg = cfg or ScanConfig()
    if cfg.credit_basis not in ("natural", "mid"):
        raise ValueError("credit_basis must be 'natural' or 'mid'")
    groups: dict[tuple[str, date, str], list[ChainRow]] = {}
    for r in rows:
        if cfg.universe is not None and r.underlying not in cfg.universe:
            continue
        if not (cfg.min_underlying_price <= r.underlying_price <= cfg.max_underlying_price):
            continue
        if not (cfg.min_dte <= r.dte <= cfg.max_dte):
            continue
        groups.setdefault((r.underlying, r.expiration, r.right), []).append(r)

    out: list[SpreadCandidate] = []
    for (underlying, expiration, right), legs in groups.items():
        spread_type = BULL_PUT if right == "put" else BEAR_CALL
        if spread_type not in cfg.spread_types:
            continue
        by_strike = {leg.strike: leg for leg in legs}
        for short in legs:
            spot = short.underlying_price
            # The short leg must itself be out of the money.
            if right == "put" and not short.strike < spot:
                continue
            if right == "call" and not short.strike > spot:
                continue
            p_otm = prob_otm_from_delta(short.delta)
            if p_otm < cfg.min_prob_otm - 1e-12:
                continue
            if not _leg_liquid(short, cfg):
                continue
            for width in cfg.wing_widths:
                if right == "put":
                    long_strike = round(short.strike - width, 4)   # buy the lower put
                else:
                    long_strike = round(short.strike + width, 4)   # buy the higher call
                long = by_strike.get(long_strike)
                if long is None or not _leg_liquid(long, cfg):
                    continue
                mid_credit = round(short.mid - long.mid, 4)
                natural_credit = round(short.bid - long.ask, 4)
                credit = natural_credit if cfg.credit_basis == "natural" else mid_credit
                if not credit > cfg.min_credit:
                    continue
                if credit >= width:
                    continue  # inconsistent quotes
                max_risk = round((width - credit) * 100.0, 2)
                raw, contracts, total = size_position(max_risk, cfg)
                out.append(
                    SpreadCandidate(
                        spread_type=spread_type,
                        underlying=underlying,
                        underlying_price=spot,
                        expiration=expiration,
                        dte=short.dte,
                        short_strike=short.strike,
                        long_strike=long_strike,
                        width=width,
                        net_credit=credit,
                        mid_credit=mid_credit,
                        natural_credit=natural_credit,
                        max_risk_per_spread=max_risk,
                        prob_otm=p_otm,
                        short_delta=short.delta,
                        raw_contracts=raw,
                        contracts=contracts,
                        total_risk=total,
                        min_open_interest=min(short.open_interest, long.open_interest),
                        min_volume=min(short.volume, long.volume),
                        max_leg_spread=round(max(short.ask - short.bid, long.ask - long.bid), 4),
                        liquidity_score=_liquidity_score(short, long),
                        is_mini_index=underlying in cfg.mini_index_etfs,
                    )
                )
    return out


def rank_candidates(
    candidates: Iterable[SpreadCandidate],
    cfg: ScanConfig | None = None,
    context: MarketContext | None = None,
) -> list[SpreadCandidate]:
    """Score and sort candidates, best first.

    score = P(OTM)
            + mini_index_boost (mini-index ETFs only)
            + context_tilt_weight * bias * (+1 for bull put, -1 for bear call)

    Ties break by P(OTM), then net credit, then liquidity.
    """
    cfg = cfg or ScanConfig()
    bias = context.bias() if context is not None else 0.0
    scored = []
    for c in candidates:
        direction = 1.0 if c.spread_type == BULL_PUT else -1.0
        score = (
            c.prob_otm
            + (cfg.mini_index_boost if c.is_mini_index else 0.0)
            + cfg.context_tilt_weight * bias * direction
        )
        scored.append(replace(c, score=round(score, 6)))
    scored.sort(
        key=lambda c: (
            -c.score, -c.prob_otm, -c.net_credit, -c.liquidity_score,
            c.underlying, c.expiration, c.spread_type, -c.short_strike, c.width,
        )
    )
    return scored


def scan(
    provider: ChainProvider,
    cfg: ScanConfig | None = None,
    context: MarketContext | None = None,
) -> list[SpreadCandidate]:
    """Run the full scan: load rows, filter, rank."""
    cfg = cfg or ScanConfig()
    return rank_candidates(find_spreads(provider.rows(), cfg), cfg, context)


def format_table(candidates: Sequence[SpreadCandidate], limit: int = 15) -> str:
    """Format candidates as a fixed-width text table."""
    header = (
        f"{'#':>2}  {'Type':<9}  {'Und':<5}  {'Spot':>7}  {'Short':>7}  {'Long':>7}  {'W':>4}  "
        f"{'Expiration':<10}  {'DTE':>3}  {'Credit':>6}  {'MidCr':>6}  {'MaxRisk':>7}  "
        f"{'RawN':>4}  {'N':>2}  {'TotalRisk':>9}  {'P(OTM)':>6}  {'MinOI':>6}  {'MinVol':>6}  {'LegSprd':>7}"
    )
    lines = [header, "-" * len(header)]
    for i, c in enumerate(candidates[:limit], 1):
        lines.append(
            f"{i:>2}  {c.spread_type:<9}  {c.underlying:<5}  {c.underlying_price:>7.2f}  "
            f"{c.short_strike:>7.2f}  {c.long_strike:>7.2f}  {c.width:>4.1f}  "
            f"{c.expiration.isoformat():<10}  {c.dte:>3}  {c.net_credit:>6.2f}  {c.mid_credit:>6.2f}  "
            f"{c.max_risk_per_spread:>7.0f}  {c.raw_contracts:>4}  {c.contracts:>2}  {c.total_risk:>9.0f}  "
            f"{c.prob_otm:>6.1%}  {c.min_open_interest:>6}  {c.min_volume:>6}  {c.max_leg_spread:>7.2f}"
        )
    if not candidates:
        lines.append("(no candidates passed the filters)")
    return "\n".join(lines)


def prob_otm_from_delta(delta: float) -> float:
    """Approximate P(leg finishes OTM) = 1 - abs(delta). See module docstring."""
    return 1.0 - abs(float(delta))
