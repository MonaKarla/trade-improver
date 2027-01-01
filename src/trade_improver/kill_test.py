"""Walk-forward kill test of the quantile-neighbour execution-shift idea.

HONESTY
-------
* Underlying SPX closes, Cboe volatility indices (VIX9D, VIX, VIX3M, SKEW,
  VVIX), and FOMC/CPI/NFP event dates are REAL historical data.
* Option prices are still MODELED (Black-Scholes over the Cboe VIX surface
  with SKEW smile and modeled bid/ask half-spread), NOT observed option quotes.
* Every walk-forward decision at day t uses only days <= t - min_separation
  whose trades have fully resolved before t, with standardization and quantile
  cutoffs computed strictly from that past pool.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import sqrt

import numpy as np
import pandas as pd

from event_filter.events import CsvEventProvider
from event_filter.modes import filter_for_mode
from event_filter.pipeline import average_only

from .actions import UNCHANGED, Action, Leg, Stage, Trade, enumerate_actions
from .backtest import FINAL_EXIT
from .condor_usecase import (
    EXPIRY_CALENDAR_DAYS,
    LIMIT_STEP,
    SCAN_MAX_ABS_RETURN_20D,
    SCAN_MAX_VOL,
    SCAN_MIN_VOL,
    SHORT_SIGMA,
    SIMILARITY_FEATURES,
    STRIKE_GRID,
    STRIKE_STEP,
    WING_WIDTH,
    CondorSignal,
    _round_to,
    prepare_features,
)
from .execution import DEFAULT_EXECUTION, ExecutionConfig, simulate_realistic_entry
from .feeder import ROOT, get_feeder_config, historical_path, load_historical_ohlcv, resolve_path
from .pricing import DEFAULT_PRICING, PricingConfig, mark, prepare_priced_data
from scipy.spatial.distance import pdist

from .similarity_stats import load_similarity_stats_config
from .volatility import add_volatility_features


@dataclass(frozen=True)
class ReplayTable:
    """Per-day, per-action outcomes across the entry shift grid."""

    dates: pd.DatetimeIndex
    positions: np.ndarray          # integer positions in the underlying OHLCV frame
    actions: tuple[Action, ...]
    pnl: pd.DataFrame              # index=positions, columns=action names
    filled: pd.DataFrame           # index=positions, columns=action names (bool)
    improvement: pd.DataFrame      # pnl - pnl["unchanged"]
    features: pd.DataFrame         # feature matrix aligned to positions
    weights: dict[str, float]


def build_condor_priced(
    data: pd.DataFrame,
    features: pd.DataFrame,
    day: int,
    pricing_config: PricingConfig = DEFAULT_PRICING,
) -> CondorSignal:
    """Construct the iron condor proposed at the close of day using pricing_config."""
    dt = pd.Timestamp(data.index[day])
    spot = float(data["close"].iloc[day])
    vol = float(data["implied_volatility"].iloc[day])
    expiry = dt + pd.Timedelta(days=EXPIRY_CALENDAR_DAYS)
    expected_sd = spot * vol * sqrt(EXPIRY_CALENDAR_DAYS / 365.0)
    short_put = _round_to(spot - SHORT_SIGMA * expected_sd, STRIKE_GRID, "down")
    short_call = _round_to(spot + SHORT_SIGMA * expected_sd, STRIKE_GRID, "up")
    legs = (
        Leg("put", short_put - WING_WIDTH, 1),
        Leg("put", short_put, -1),
        Leg("call", short_call, -1),
        Leg("call", short_call + WING_WIDTH, 1),
    )
    value, _ = mark(legs, expiry, dt, data.iloc[day], config=pricing_config)
    credit = -value
    trade = Trade(
        legs,
        expiry,
        round(max(credit, 0.01), 2),
        side="credit",
        market=True,
    )
    return CondorSignal(day, dt, spot, vol, trade, credit)


def passes_scanner(features: pd.DataFrame, day: int) -> bool:
    """Same calm, non-trending market filter as condor_usecase.scan_condor."""
    row = features.iloc[day]
    if not np.isfinite(row[list(SIMILARITY_FEATURES)]).all():
        return False
    if not (SCAN_MIN_VOL <= row["vol_20d"] <= SCAN_MAX_VOL):
        return False
    if abs(row["return_20d"]) > SCAN_MAX_ABS_RETURN_20D:
        return False
    return True


def load_real_dataset(
    *,
    feature_mode: str = "price_vol",
    event_mode: str = "event_day",
    events_path: str = "event_filter/data/us_macro_events.csv",
    pricing_config: PricingConfig = DEFAULT_PRICING,
    feeder_config: dict | None = None,
    similarity_config: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float], list[int], dict]:
    """Load real SPX + Cboe data, attach features/surface, and keep AVERAGE days."""
    fc = get_feeder_config() if feeder_config is None else feeder_config
    sc = load_similarity_stats_config() if similarity_config is None else similarity_config
    data_path = historical_path(fc)
    if data_path.resolve().is_relative_to((ROOT / "data/sample").resolve()):
        raise ValueError("Kill test requires real market data, not data/sample files.")

    loaded = load_historical_ohlcv(fc)
    ohlcv = loaded[["open", "high", "low", "close", "volume"]].copy()

    ev_path = resolve_path(events_path)
    provider = CsvEventProvider(ev_path)
    if provider.is_simulated:
        raise ValueError("Kill test refuses simulated events on real market data.")
    events = provider.events()

    features = prepare_features(ohlcv)
    weights = {name: 1.0 for name in SIMILARITY_FEATURES}
    if feature_mode == "price_vol":
        features, vol_w, _, _ = add_volatility_features(features, sc["volatility"])
        weights.update(vol_w)
    elif feature_mode != "price_only":
        raise ValueError(f"Unsupported feature_mode for kill test: {feature_mode!r}")

    priced, surface_cov = prepare_priced_data(ohlcv, features, pricing_config)
    cols = list(weights)
    finite_feat = np.isfinite(features[cols].to_numpy(dtype=float)).all(axis=1)
    finite_iv = np.isfinite(priced["implied_volatility"].to_numpy(dtype=float))
    valid = [int(i) for i in np.flatnonzero(finite_feat & finite_iv)]

    ef = filter_for_mode(events, event_mode)
    kept, special = average_only(
        pd.DatetimeIndex(ohlcv.index), valid, ef, ticker=fc["historical"]["symbol"]
    )
    meta = {
        "symbol": fc["historical"]["symbol"],
        "source": fc["historical"]["source"],
        "loaded_days": len(ohlcv),
        "loaded_start": pd.Timestamp(ohlcv.index[0]).date().isoformat(),
        "loaded_end": pd.Timestamp(ohlcv.index[-1]).date().isoformat(),
        "average_days": len(kept),
        "excluded_special": len(special),
        "event_mode": event_mode,
        "feature_mode": feature_mode,
        "pricing_model": pricing_config.model,
        "surface_coverage": surface_cov,
    }
    return priced, features, weights, kept, meta


def replay_action_grid(
    priced: pd.DataFrame,
    features: pd.DataFrame,
    candidate_days: list[int],
    weights: dict[str, float],
    *,
    pricing_config: PricingConfig = DEFAULT_PRICING,
    execution_config: ExecutionConfig | None = None,
    use_scanner_filter: bool = True,
) -> ReplayTable:
    """Replay the full entry action grid on eligible days and record outcomes."""
    exec_cfg = (
        replace(
            DEFAULT_EXECUTION,
            model="realistic",
            half_spread_per_leg=pricing_config.half_spread_per_leg,
            spread_vol_multiplier=pricing_config.spread_vol_multiplier,
            reference_vol=pricing_config.reference_vol,
        )
        if execution_config is None
        else execution_config
    )
    actions = tuple(enumerate_actions(Stage.ENTRY))
    action_names = [a.name for a in actions]
    n = len(priced)

    signal_days: list[int] = []
    pnl_rows: list[list[float]] = []
    fill_rows: list[list[bool]] = []
    for day in candidate_days:
        if day + FINAL_EXIT >= n:
            continue
        if use_scanner_filter and not passes_scanner(features, day):
            continue
        sig = build_condor_priced(priced, features, day, pricing_config=pricing_config)
        row_pnl: list[float] = []
        row_fill: list[bool] = []
        for action in actions:
            res = simulate_realistic_entry(
                priced,
                sig,
                action,
                exec_cfg,
                limit_step=LIMIT_STEP,
                strike_step=STRIKE_STEP,
                pricing_config=pricing_config,
            )
            row_pnl.append(res.pnl)
            row_fill.append(res.filled)
        signal_days.append(day)
        pnl_rows.append(row_pnl)
        fill_rows.append(row_fill)

    pos = np.asarray(signal_days, dtype=int)
    pnl = pd.DataFrame(pnl_rows, index=pos, columns=action_names, dtype=float)
    filled = pd.DataFrame(fill_rows, index=pos, columns=action_names, dtype=bool)
    improvement = pnl.sub(pnl[UNCHANGED.name], axis=0)
    dates = pd.DatetimeIndex(priced.index[pos])
    feat = features.iloc[pos][list(weights)].copy()
    feat.index = pos
    return ReplayTable(
        dates=dates,
        positions=pos,
        actions=actions,
        pnl=pnl,
        filled=filled,
        improvement=improvement,
        features=feat,
        weights=dict(weights),
    )


@dataclass(frozen=True)
class CausalMatch:
    """Strictly walk-forward neighbour match for one test day."""

    row_index: int              # index into ReplayTable
    day_position: int           # position in the underlying OHLCV frame
    past_pool_size: int
    cutoff: float | None
    neighbour_indices: tuple[int, ...]   # indices into ReplayTable


def eligible_past_indices(
    positions: np.ndarray,
    row_index: int,
    *,
    min_separation_trading_days: int = 20,
) -> np.ndarray:
    """Indices j < row_index separated by >= min_separation and fully resolved."""
    t = int(positions[row_index])
    max_pos = min(t - int(min_separation_trading_days), t - FINAL_EXIT)
    past = positions[:row_index]
    return np.flatnonzero(past <= max_pos)


def _past_quantile_cutoff(z_past: np.ndarray, weights: np.ndarray, quantile_percent: float) -> float:
    """Distance cutoff for the nearest q% of distinct unordered pairs in the past pool."""
    if len(z_past) < 2:
        return -1.0
    w_norm = weights / weights.sum()
    dists = pdist(z_past * np.sqrt(w_norm), metric="euclidean")
    k = int(np.floor(len(dists) * quantile_percent / 100.0 + 1e-9))
    if k <= 0:
        return -1.0
    k = min(k, len(dists))
    return float(np.partition(dists, k - 1)[k - 1])


def causal_neighbours(
    table: ReplayTable,
    row_index: int,
    *,
    quantile_percent: float = 1.0,
    min_separation_trading_days: int = 20,
    min_history_days: int = 120,
) -> CausalMatch:
    """Find past analogues for row_index using strictly past standardization and quantile."""
    eligible = eligible_past_indices(
        table.positions,
        row_index,
        min_separation_trading_days=min_separation_trading_days,
    )
    day_pos = int(table.positions[row_index])
    if len(eligible) < min_history_days:
        return CausalMatch(row_index, day_pos, int(len(eligible)), None, ())

    cols = list(table.weights)
    w = np.asarray([table.weights[c] for c in cols], dtype=float)
    x_all = table.features[cols].to_numpy(dtype=float)
    x_past = x_all[eligible]
    x_today = x_all[row_index]

    mean = x_past.mean(axis=0)
    scale = x_past.std(axis=0)
    scale[scale < 1e-12] = 1.0
    z_past = (x_past - mean) / scale
    z_today = (x_today - mean) / scale

    cutoff = _past_quantile_cutoff(z_past, w, quantile_percent)
    if cutoff < 0:
        return CausalMatch(row_index, day_pos, int(len(eligible)), None, ())

    diff = z_past - z_today
    dists = np.sqrt(((diff * diff) * w).sum(axis=1) / w.sum())
    matched_local = np.flatnonzero(dists <= cutoff)
    matched = tuple(int(eligible[i]) for i in matched_local)
    return CausalMatch(row_index, day_pos, int(len(eligible)), cutoff, matched)


@dataclass(frozen=True)
class PolicyChoice:
    action: Action
    mean_improvement: float
    agreement: float
    abstained: bool
    reason: str


def choose_neighbour_action(
    table: ReplayTable,
    neighbour_indices: tuple[int, ...],
    *,
    min_neighbours: int = 5,
    min_agreement: float = 0.5,
) -> PolicyChoice:
    """Pick the action with best mean improvement among neighbours, or abstain.

    Abstains (returns UNCHANGED) when fewer than min_neighbours exist or when
    no non-raw action beats raw with strictly positive mean improvement and
    agreement > min_agreement.
    """
    if len(neighbour_indices) < min_neighbours:
        return PolicyChoice(UNCHANGED, 0.0, 0.0, True, "too_few_neighbours")

    idx = list(neighbour_indices)
    best: tuple[float, float, int, Action] | None = None
    for action in table.actions:
        if action == UNCHANGED:
            continue
        diffs = table.improvement[action.name].iloc[idx].to_numpy(dtype=float)
        mean_imp = float(diffs.mean())
        agreement = float(np.mean(diffs > 1e-12))
        if mean_imp > 1e-12 and agreement > min_agreement:
            rank = (mean_imp, agreement, -action.complexity)
            if best is None or rank > (best[0], best[1], best[2]):
                best = (mean_imp, agreement, -action.complexity, action)

    if best is None:
        return PolicyChoice(UNCHANGED, 0.0, 0.0, True, "no_agreed_improvement")
    return PolicyChoice(best[3], best[0], best[1], False, "adjusted")
