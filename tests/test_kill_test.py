"""Tests for the walk-forward kill test."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from trade_improver.actions import Stage, enumerate_actions  # noqa: E402
from trade_improver.execution import DEFAULT_EXECUTION  # noqa: E402
from trade_improver.kill_test import load_real_dataset, replay_action_grid  # noqa: E402
from trade_improver.pricing import PricingConfig  # noqa: E402


def test_action_grid_replay_records_all_actions_and_spread_cost():
    vix_cfg = PricingConfig(model="vix_surface", half_spread_per_leg=0.10)
    priced, features, weights, kept, meta = load_real_dataset(
        feature_mode="price_vol", pricing_config=vix_cfg
    )
    assert meta["average_days"] == 1130
    # Replay a small slice for fast unit testing.
    subset = kept[:40]
    table = replay_action_grid(priced, features, subset, weights, pricing_config=vix_cfg)
    expected_actions = [a.name for a in enumerate_actions(Stage.ENTRY)]
    assert list(table.pnl.columns) == expected_actions
    assert len(table.pnl) > 10
    assert np.allclose(table.improvement["unchanged"].to_numpy(), 0.0)
    assert np.isfinite(table.pnl.to_numpy()).all()

    # Zero-spread execution should yield strictly higher P&L on filled trades.
    free_exec = replace(
        DEFAULT_EXECUTION,
        model="realistic",
        half_spread_per_leg=0.0,
        commission_per_contract=0.0,
        trade_through=0.0,
    )
    free_table = replay_action_grid(
        priced, features, subset, weights, pricing_config=vix_cfg, execution_config=free_exec
    )
    assert float(free_table.pnl["unchanged"].mean()) > float(table.pnl["unchanged"].mean())


def _synthetic_replay(n=180, seed=42):
    import pandas as pd
    from trade_improver.actions import Action
    from trade_improver.kill_test import ReplayTable

    rng = np.random.default_rng(seed)
    positions = np.arange(n, dtype=int) * 1
    dates = pd.bdate_range("2022-01-03", periods=n)
    feat = pd.DataFrame(
        {"f1": rng.normal(0, 1, n), "f2": rng.normal(0, 1, n)},
        index=positions,
    )
    actions = (Action(), Action(strike_steps=1), Action(delay=1))
    names = [a.name for a in actions]
    pnl = pd.DataFrame(rng.normal(0, 1, (n, len(actions))), index=positions, columns=names)
    filled = pd.DataFrame(True, index=positions, columns=names)
    return ReplayTable(
        dates=dates,
        positions=positions,
        actions=actions,
        pnl=pnl,
        filled=filled,
        improvement=pnl.sub(pnl["unchanged"], axis=0),
        features=feat,
        weights={"f1": 1.0, "f2": 1.0},
    )


def test_causal_neighbours_no_lookahead_and_monotonicity():
    from trade_improver.backtest import FINAL_EXIT
    from trade_improver.kill_test import causal_neighbours

    table = _synthetic_replay(n=180)
    idx = 150
    m1 = causal_neighbours(table, idx, quantile_percent=1.0, min_separation_trading_days=20, min_history_days=50)
    m2 = causal_neighbours(table, idx, quantile_percent=2.0, min_separation_trading_days=20, min_history_days=50)
    m5 = causal_neighbours(table, idx, quantile_percent=5.0, min_separation_trading_days=20, min_history_days=50)

    assert m1.cutoff is not None and m2.cutoff is not None and m5.cutoff is not None
    assert m1.cutoff <= m2.cutoff <= m5.cutoff
    assert set(m1.neighbour_indices) <= set(m2.neighbour_indices) <= set(m5.neighbour_indices)
    for j in m5.neighbour_indices:
        assert table.positions[idx] - table.positions[j] >= 20
        assert table.positions[j] + FINAL_EXIT <= table.positions[idx]

    # Scramble everything strictly after idx; match at idx must be bit-for-bit identical.
    mutated = _synthetic_replay(n=180)
    mutated.features.iloc[idx + 1 :] = 999.0
    m1_after = causal_neighbours(mutated, idx, quantile_percent=1.0, min_separation_trading_days=20, min_history_days=50)
    assert m1_after == m1

    # Too little history returns empty match.
    early = causal_neighbours(table, 30, quantile_percent=5.0, min_separation_trading_days=20, min_history_days=50)
    assert early.cutoff is None and early.neighbour_indices == ()
