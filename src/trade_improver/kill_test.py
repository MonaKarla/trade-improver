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

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from math import sqrt

import numpy as np
import pandas as pd

from event_filter.events import CsvEventProvider
from event_filter.modes import filter_for_mode
from event_filter.pipeline import average_only

from config.loader import load_settings, require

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
from .evaluation import block_bootstrap_means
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


def max_drawdown(pnls: np.ndarray) -> float:
    """Maximum peak-to-trough drop of cumulative P&L (non-negative, in P&L units)."""
    arr = np.asarray(pnls, dtype=float)
    if len(arr) == 0:
        return 0.0
    cum = np.concatenate(([0.0], np.cumsum(arr)))
    peaks = np.maximum.accumulate(cum)
    return float(np.max(peaks - cum))


def strategy_metrics(pnls: np.ndarray, chosen_actions: list[str]) -> dict:
    arr = np.asarray(pnls, dtype=float)
    n = len(arr)
    if n == 0:
        return {
            "trades": 0,
            "mean_pnl": 0.0,
            "total_pnl": 0.0,
            "win_rate": 0.0,
            "max_drawdown": 0.0,
            "pct_adjusted": 0.0,
        }
    return {
        "trades": int(n),
        "mean_pnl": float(arr.mean()),
        "total_pnl": float(arr.sum()),
        "win_rate": float(100.0 * np.mean(arr > 1e-12)),
        "max_drawdown": max_drawdown(arr),
        "pct_adjusted": float(100.0 * np.mean([a != UNCHANGED.name for a in chosen_actions])),
    }


def bootstrap_diff_ci(
    a: np.ndarray,
    b: np.ndarray,
    *,
    samples: int = 5000,
    block_length: int = 20,
    confidence: float = 0.95,
    seed: int = 7,
) -> dict:
    """Moving-block bootstrap CI for mean(a - b)."""
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if len(diff) == 0:
        return {"mean_diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "block_length": block_length}
    boots = block_bootstrap_means(
        diff, samples=samples, block_length=block_length, seed=seed
    )
    alpha = (1.0 - confidence) / 2.0
    return {
        "mean_diff": float(diff.mean()),
        "ci_low": float(np.quantile(boots, alpha)),
        "ci_high": float(np.quantile(boots, 1.0 - alpha)),
        "block_length": int(min(block_length, len(diff))),
        "bootstrap_samples": int(samples),
        "confidence": float(confidence),
    }


def evaluate_quantile(
    table: ReplayTable,
    *,
    quantile_percent: float = 1.0,
    min_separation_trading_days: int = 20,
    min_history_days: int = 120,
    min_neighbours: int = 5,
    min_agreement: float = 0.5,
    bootstrap_samples: int = 5000,
    block_length: int = 20,
    confidence: float = 0.95,
    seed: int = 7,
) -> dict:
    """Run strictly walk-forward neighbour policy and baselines for one quantile q."""
    action_names = [a.name for a in table.actions]
    complexity = {a.name: a.complexity for a in table.actions}
    rng = np.random.default_rng(seed)

    test_indices: list[int] = []
    pol_pnl: list[float] = []
    pol_actions: list[str] = []
    pol_abstain_few = 0
    pol_abstain_vote = 0
    pol_neighbour_counts: list[int] = []

    raw_pnl: list[float] = []
    wf_fixed_pnl: list[float] = []
    wf_fixed_actions: list[str] = []
    rand_pnl: list[float] = []
    rand_actions: list[str] = []

    pnl_values = table.pnl.to_numpy(dtype=float)
    col_idx = {name: i for i, name in enumerate(action_names)}
    unchanged_col = col_idx[UNCHANGED.name]

    for row_i in range(len(table.positions)):
        eligible = eligible_past_indices(
            table.positions,
            row_i,
            min_separation_trading_days=min_separation_trading_days,
        )
        if len(eligible) < min_history_days:
            continue

        match = causal_neighbours(
            table,
            row_i,
            quantile_percent=quantile_percent,
            min_separation_trading_days=min_separation_trading_days,
            min_history_days=min_history_days,
        )
        choice = choose_neighbour_action(
            table,
            match.neighbour_indices,
            min_neighbours=min_neighbours,
            min_agreement=min_agreement,
        )
        if choice.reason == "too_few_neighbours":
            pol_abstain_few += 1
        elif choice.reason == "no_agreed_improvement":
            pol_abstain_vote += 1

        # Walk-forward best single fixed action chosen strictly on eligible past.
        past_means = pnl_values[eligible].mean(axis=0)
        best_fixed_name = max(
            action_names,
            key=lambda name: (float(past_means[col_idx[name]]), -complexity[name]),
        )

        rand_name = action_names[int(rng.integers(0, len(action_names)))]

        test_indices.append(row_i)
        pol_neighbour_counts.append(len(match.neighbour_indices))
        pol_actions.append(choice.action.name)
        pol_pnl.append(float(pnl_values[row_i, col_idx[choice.action.name]]))
        raw_pnl.append(float(pnl_values[row_i, unchanged_col]))
        wf_fixed_actions.append(best_fixed_name)
        wf_fixed_pnl.append(float(pnl_values[row_i, col_idx[best_fixed_name]]))
        rand_actions.append(rand_name)
        rand_pnl.append(float(pnl_values[row_i, col_idx[rand_name]]))

    if not test_indices:
        raise ValueError("No test days met min_history_days.")

    # In-sample oracle best single fixed action over the evaluated test window (reference only).
    test_mat = pnl_values[test_indices]
    test_means = test_mat.mean(axis=0)
    oracle_name = max(
        action_names,
        key=lambda name: (float(test_means[col_idx[name]]), -complexity[name]),
    )
    oracle_pnl = test_mat[:, col_idx[oracle_name]]
    oracle_actions = [oracle_name] * len(test_indices)

    pol_arr = np.asarray(pol_pnl, dtype=float)
    raw_arr = np.asarray(raw_pnl, dtype=float)
    wf_arr = np.asarray(wf_fixed_pnl, dtype=float)
    rand_arr = np.asarray(rand_pnl, dtype=float)

    ci_vs_wf = bootstrap_diff_ci(
        pol_arr, wf_arr,
        samples=bootstrap_samples, block_length=block_length,
        confidence=confidence, seed=seed,
    )
    ci_vs_raw = bootstrap_diff_ci(
        pol_arr, raw_arr,
        samples=bootstrap_samples, block_length=block_length,
        confidence=confidence, seed=seed,
    )
    verdict = "SURVIVED" if ci_vs_wf["ci_low"] > 0.0 else "KILLED"

    wf_counts = pd.Series(wf_fixed_actions).value_counts().to_dict()
    pol_counts = pd.Series(pol_actions).value_counts().head(5).to_dict()

    return {
        "quantile_percent": float(quantile_percent),
        "test_days": len(test_indices),
        "test_start": pd.Timestamp(table.dates[test_indices[0]]).date().isoformat(),
        "test_end": pd.Timestamp(table.dates[test_indices[-1]]).date().isoformat(),
        "median_neighbours": float(np.median(pol_neighbour_counts)),
        "abstain_too_few_neighbours": int(pol_abstain_few),
        "abstain_no_agreed_improvement": int(pol_abstain_vote),
        "strategies": {
            "neighbour_policy": strategy_metrics(pol_arr, pol_actions),
            "raw": strategy_metrics(raw_arr, [UNCHANGED.name] * len(test_indices)),
            "best_fixed_wf": strategy_metrics(wf_arr, wf_fixed_actions),
            "best_fixed_oracle": {
                **strategy_metrics(oracle_pnl, oracle_actions),
                "oracle_action": oracle_name,
            },
            "random": strategy_metrics(rand_arr, rand_actions),
        },
        "diff_vs_best_fixed_wf": ci_vs_wf,
        "diff_vs_raw": ci_vs_raw,
        "verdict": verdict,
        "top_policy_actions": {str(k): int(v) for k, v in pol_counts.items()},
        "wf_fixed_action_counts": {str(k): int(v) for k, v in wf_counts.items()},
    }



@dataclass(frozen=True)
class KillTestConfig:
    feature_mode: str = "price_vol"
    quantiles_percent: tuple[float, ...] = (1.0, 2.0, 5.0)
    event_mode: str = "event_day"
    events_path: str = "event_filter/data/us_macro_events.csv"
    min_separation_trading_days: int = 20
    min_history_days: int = 120
    min_neighbours: int = 5
    min_agreement: float = 0.5
    use_scanner_filter: bool = True
    bootstrap_samples: int = 5000
    block_length: int = 20
    confidence: float = 0.95
    seed: int = 7
    output_dir: str = "results/kill_test"


DEFAULT_KILL_TEST = KillTestConfig()


def load_kill_test_config(path: str | Path | None = None) -> KillTestConfig:
    """Load config/kill_test.json with validation."""
    def validate(c: dict) -> None:
        require(c["feature_mode"] in ("price_vol", "price_only"),
                "feature_mode must be 'price_vol' or 'price_only'")
        require(c["event_mode"] in ("event_day", "event_window", "none"),
                "event_mode must be 'event_day', 'event_window', or 'none'")
        qs = c["quantiles_percent"]
        require(isinstance(qs, list) and len(qs) > 0 and all(0 < float(q) < 100 for q in qs),
                "quantiles_percent must be a non-empty list of values in (0, 100)")

    raw = load_settings(
        "kill_test",
        {
            "feature_mode": DEFAULT_KILL_TEST.feature_mode,
            "quantiles_percent": list(DEFAULT_KILL_TEST.quantiles_percent),
            "event_mode": DEFAULT_KILL_TEST.event_mode,
            "events_path": DEFAULT_KILL_TEST.events_path,
            "min_separation_trading_days": DEFAULT_KILL_TEST.min_separation_trading_days,
            "min_history_days": DEFAULT_KILL_TEST.min_history_days,
            "min_neighbours": DEFAULT_KILL_TEST.min_neighbours,
            "min_agreement": DEFAULT_KILL_TEST.min_agreement,
            "use_scanner_filter": DEFAULT_KILL_TEST.use_scanner_filter,
            "bootstrap_samples": DEFAULT_KILL_TEST.bootstrap_samples,
            "block_length": DEFAULT_KILL_TEST.block_length,
            "confidence": DEFAULT_KILL_TEST.confidence,
            "seed": DEFAULT_KILL_TEST.seed,
            "output_dir": DEFAULT_KILL_TEST.output_dir,
        },
        path,
        bounds={
            "min_separation_trading_days": (1, 250),
            "min_history_days": (20, 1000),
            "min_neighbours": (1, 100),
            "min_agreement": (0.0, 1.0),
            "bootstrap_samples": (100, 100000),
            "block_length": (1, 120),
            "confidence": (0.5, 0.999),
        },
        validate=validate,
    )
    qs = tuple(float(q) for q in raw["quantiles_percent"])
    if not qs or any(not (0.0 < q < 100.0) for q in qs):
        raise ValueError(f"quantiles_percent must be non-empty values in (0, 100), got {qs!r}")
    return KillTestConfig(
        feature_mode=str(raw["feature_mode"]),
        quantiles_percent=qs,
        event_mode=str(raw["event_mode"]),
        events_path=str(raw["events_path"]),
        min_separation_trading_days=int(raw["min_separation_trading_days"]),
        min_history_days=int(raw["min_history_days"]),
        min_neighbours=int(raw["min_neighbours"]),
        min_agreement=float(raw["min_agreement"]),
        use_scanner_filter=bool(raw["use_scanner_filter"]),
        bootstrap_samples=int(raw["bootstrap_samples"]),
        block_length=int(raw["block_length"]),
        confidence=float(raw["confidence"]),
        seed=int(raw["seed"]),
        output_dir=str(raw["output_dir"]),
    )


def run_kill_test(
    config: KillTestConfig | None = None,
    pricing_config: PricingConfig | None = None,
    execution_config: ExecutionConfig | None = None,
) -> dict:
    """Run the full walk-forward kill test on real SPX + Cboe data across configured quantiles."""
    cfg = config or load_kill_test_config()
    pcfg = pricing_config or PricingConfig.from_config()

    priced, features, weights, kept, meta = load_real_dataset(
        feature_mode=cfg.feature_mode,
        event_mode=cfg.event_mode,
        events_path=cfg.events_path,
        pricing_config=pcfg,
    )
    table = replay_action_grid(
        priced,
        features,
        kept,
        weights,
        pricing_config=pcfg,
        execution_config=execution_config,
        use_scanner_filter=cfg.use_scanner_filter,
    )
    meta = {
        **meta,
        "events_path": cfg.events_path,
        "candidate_days": len(table.positions),
        "use_scanner_filter": cfg.use_scanner_filter,
    }
    per_quantile = [
        evaluate_quantile(
            table,
            quantile_percent=q,
            min_separation_trading_days=cfg.min_separation_trading_days,
            min_history_days=cfg.min_history_days,
            min_neighbours=cfg.min_neighbours,
            min_agreement=cfg.min_agreement,
            bootstrap_samples=cfg.bootstrap_samples,
            block_length=cfg.block_length,
            confidence=cfg.confidence,
            seed=cfg.seed,
        )
        for q in cfg.quantiles_percent
    ]
    overall = (
        "SURVIVED" if any(r["verdict"] == "SURVIVED" for r in per_quantile) else "KILLED"
    )
    return {
        "overall_verdict": overall,
        "dataset": {k: v for k, v in meta.items() if k != "candidate_positions"},
        "config": asdict(cfg),
        "pricing_config": asdict(pcfg),
        "action_count": len(table.actions),
        "results": per_quantile,
    }


def render_kill_test_markdown(summary: dict) -> str:
    """Render a plain-spoken markdown report of the walk-forward kill test."""
    ds = summary["dataset"]
    cfg = summary["config"]
    pcfg = summary["pricing_config"]
    overall = summary["overall_verdict"]

    lines = [
        f"# Walk-Forward Kill Test — Verdict: {overall}",
        "",
        "## Verdict",
        "",
    ]
    if overall == "KILLED":
        qlist = ", ".join(f"{q:g}%" for q in cfg["quantiles_percent"])
        lines.append(
            f"**KILLED.** Across every tested similarity quantile ({qlist}), "
            "the walk-forward neighbour-vote policy does **not** beat the walk-forward "
            "best single fixed action outside the 95% moving-block bootstrap confidence interval."
        )
    else:
        survived = ", ".join(
            f"{r['quantile_percent']:g}%"
            for r in summary["results"]
            if r["verdict"] == "SURVIVED"
        )
        lines.append(
            f"**SURVIVED** at q = {survived}: the neighbour-vote policy beat the "
            "walk-forward best single fixed action with a strictly positive 95% "
            "block-bootstrap lower bound."
        )

    lines.extend([
        "",
        "## Data & Pricer Setup",
        "",
        f"- **Market data**: `{ds['symbol']}` via `{ds['source']}` ({ds['loaded_days']} trading days, {ds['loaded_start']} to {ds['loaded_end']})",
        f"- **Event filter**: `{ds['event_mode']}` using `{ds['events_path']}` ({ds['average_days']} average days, {ds['excluded_special']} special excluded; {ds['candidate_days']} candidate days after scanner filter={ds['use_scanner_filter']})",
        f"- **Feature mode**: `{cfg['feature_mode']}` | **Action grid**: {summary['action_count']} entry actions",
        f"- **Option pricer**: `{pcfg['model']}` (Cboe VIX9D/VIX/VIX3M ATM IV interpolated in total variance + SKEW quadratic smile, skew_slope_scale={pcfg['skew_slope_scale']}, smile_curvature={pcfg['smile_curvature']})",
        f"- **Bid/ask spread**: half-spread {pcfg['half_spread_per_leg']} SPX pts/leg at reference vol {pcfg['reference_vol']} (vol multiplier={pcfg['spread_vol_multiplier']}; entry sells at bid / buys at ask, exit buys back at ask / sells at bid)",
        f"- **Walk-forward rules**: strictly causal past pool with separation >= {cfg['min_separation_trading_days']} trading days (and resolved before test day), min history = {cfg['min_history_days']} days, abstain if < {cfg['min_neighbours']} neighbours or best action agreement <= {cfg['min_agreement']:.0%}",
        f"- **Inference**: moving-block bootstrap ({cfg['bootstrap_samples']} resamples, block length = {cfg['block_length']} test days, {cfg['confidence']:.0%} CI)",
        "",
        "## Results by Similarity Quantile",
        "",
    ])

    strategy_labels = [
        ("neighbour_policy", "Neighbour policy (WF)"),
        ("best_fixed_wf", "Best fixed action (WF)"),
        ("raw", "Raw condor (unchanged)"),
        ("random", "Random action"),
        ("best_fixed_oracle", "Best fixed action (in-sample oracle*)"),
    ]

    for r in summary["results"]:
        q = r["quantile_percent"]
        ci_wf = r["diff_vs_best_fixed_wf"]
        ci_raw = r["diff_vs_raw"]
        oracle_act = r["strategies"]["best_fixed_oracle"]["oracle_action"]
        lines.extend([
            f"### q = {q:g}% — {r['verdict']}",
            "",
            f"Evaluated on **{r['test_days']}** out-of-sample candidate days ({r['test_start']} to {r['test_end']}). Median causal neighbours: **{r['median_neighbours']:.0f}**; abstained on {r['abstain_too_few_neighbours']} days (< {cfg['min_neighbours']} neighbours) and {r['abstain_no_agreed_improvement']} days (no agreed improvement).",
            "",
            "| Strategy | Trades | Mean P&L | Total P&L | Win rate | Max drawdown | % adjusted |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for key, label in strategy_labels:
            m = r["strategies"][key]
            name = f"{label} [`{oracle_act}`]" if key == "best_fixed_oracle" else label
            lines.append(
                f"| {name} | {m['trades']} | {m['mean_pnl']:+.3f} | {m['total_pnl']:+.2f} | "
                f"{m['win_rate']:.1f}% | {m['max_drawdown']:.2f} | {m['pct_adjusted']:.1f}% |"
            )
        top_pol = ", ".join(f"`{k}` ({v})" for k, v in r["top_policy_actions"].items())
        wf_picks = ", ".join(f"`{k}` ({v})" for k, v in r["wf_fixed_action_counts"].items())
        lines.extend([
            "",
            f"- **Policy minus Best Fixed (WF)**: mean `{ci_wf['mean_diff']:+.3f}` pts, 95% block-bootstrap CI [`{ci_wf['ci_low']:+.3f}`, `{ci_wf['ci_high']:+.3f}`] -> **{r['verdict']}**",
            f"- **Policy minus Raw**: mean `{ci_raw['mean_diff']:+.3f}` pts, 95% block-bootstrap CI [`{ci_raw['ci_low']:+.3f}`, `{ci_raw['ci_high']:+.3f}`]",
            f"- **Top policy actions**: {top_pol}",
            f"- **Walk-forward best-fixed picks**: {wf_picks}",
            "",
        ])

    lines.extend([
        "*Note: `Best fixed action (in-sample oracle*)` peeks at the full test window and is shown only as an upper-bound reference for a static rule; the kill criterion compares strictly against `Best fixed action (WF)`.*",
        "",
        "## Caveats",
        "",
        "- **Modeled option prices, not historical OPRA chains**: option marks come from Cboe VIX9D/VIX/VIX3M + SKEW smile + Black-Scholes with a vol-scaled half-spread, not real historical option quotes or intraday fills.",
        "- **Overlapping holding periods**: iron condors are held up to 9 trading days, so adjacent test days share market moves. The 20-day moving-block bootstrap accounts for short-range autocorrelation, but total P&L assumes one full position per candidate day.",
        "- **Sample size**: ~5 years of SPX data (~750 out-of-sample candidate days after the 120-day warm-up and event exclusion) covers one macro regime (2021-2026).",
        "",
    ])
    return "\n".join(lines)


def save_kill_test(summary: dict, output_dir: str | Path | None = None) -> tuple[Path, Path]:
    out = Path(output_dir or summary["config"]["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    md_path = out / "summary.md"
    json_path = out / "summary.json"
    md_path.write_text(render_kill_test_markdown(summary), encoding="utf-8")
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return md_path, json_path
