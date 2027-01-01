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
