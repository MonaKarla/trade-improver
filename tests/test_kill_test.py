"""Tests for the walk-forward kill test."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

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


def test_neighbour_vote_policy_abstains_and_selects_best():
    import pandas as pd
    from trade_improver.actions import UNCHANGED, Action
    from trade_improver.kill_test import ReplayTable, choose_neighbour_action

    actions = (UNCHANGED, Action(strike_steps=1), Action(delay=1))
    names = [a.name for a in actions]
    positions = np.arange(6, dtype=int)
    # Action 1: huge mean improvement (+10 on day 0, -1 on days 1..5 -> agreement 1/6, must abstain)
    # Action 2: steady +0.5 on 4 of 6 days, -0.1 on 2 of 6 -> agreement 4/6 > 0.5, mean > 0 -> wins
    imp = pd.DataFrame(
        {
            "unchanged": [0.0] * 6,
            "strike_up": [10.0, -1.0, -1.0, -1.0, -1.0, -1.0],
            "wait_1d": [0.5, 0.5, 0.5, 0.5, -0.1, -0.1],
        },
        index=positions,
    )
    table = ReplayTable(
        dates=pd.bdate_range("2023-01-02", periods=6),
        positions=positions,
        actions=actions,
        pnl=imp.copy(),
        filled=pd.DataFrame(True, index=positions, columns=names),
        improvement=imp,
        features=pd.DataFrame({"f": np.arange(6.0)}, index=positions),
        weights={"f": 1.0},
    )

    # Fewer than min_neighbours -> abstain.
    c_few = choose_neighbour_action(table, (0, 1, 2, 3), min_neighbours=5)
    assert c_few.action == UNCHANGED and c_few.abstained and c_few.reason == "too_few_neighbours"

    # Enough neighbours -> strike_up rejected by low agreement, wait_1d selected.
    c_ok = choose_neighbour_action(table, tuple(range(6)), min_neighbours=5, min_agreement=0.5)
    assert c_ok.action == Action(delay=1)
    assert not c_ok.abstained
    assert c_ok.agreement == pytest.approx(4 / 6)

    # Stricter agreement (0.75) rejects wait_1d too -> abstain.
    c_strict = choose_neighbour_action(table, tuple(range(6)), min_neighbours=5, min_agreement=0.75)
    assert c_strict.action == UNCHANGED and c_strict.abstained and c_strict.reason == "no_agreed_improvement"


def test_max_drawdown_and_kill_verdicts():
    import pandas as pd
    from trade_improver.actions import UNCHANGED, Action
    from trade_improver.kill_test import ReplayTable, evaluate_quantile, max_drawdown

    assert max_drawdown(np.array([1.0, 2.0, -4.0, 1.0, -2.0])) == pytest.approx(5.0)
    assert max_drawdown(np.array([1.0, 1.0, 1.0])) == pytest.approx(0.0)

    # Pure noise -> policy must be KILLED against best_fixed_wf.
    noise = _synthetic_replay(n=200, seed=11)
    res_noise = evaluate_quantile(
        noise, quantile_percent=5.0, min_history_days=60,
        bootstrap_samples=400, block_length=10, seed=7,
    )
    assert res_noise["verdict"] == "KILLED"
    assert set(res_noise["strategies"]) == {
        "neighbour_policy", "raw", "best_fixed_wf", "best_fixed_oracle", "random"
    }

    # Planted regime signal: when f1 > 0, strike_up wins +3; when f1 < 0, wait_1d wins +3.
    # Neither single fixed action can beat the neighbour policy that switches by regime.
    n = 260
    rng = np.random.default_rng(3)
    regime = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
    positions = np.arange(n, dtype=int)
    feat = pd.DataFrame({"f1": regime * 5.0 + rng.normal(0, 0.1, n)}, index=positions)
    actions = (UNCHANGED, Action(strike_steps=1), Action(delay=1))
    pnl = pd.DataFrame(
        {
            "unchanged": np.zeros(n),
            "strike_up": np.where(regime > 0, 3.0, -2.0),
            "wait_1d": np.where(regime < 0, 3.0, -2.0),
        },
        index=positions,
    )
    planted = ReplayTable(
        dates=pd.bdate_range("2022-01-03", periods=n),
        positions=positions,
        actions=actions,
        pnl=pnl,
        filled=pd.DataFrame(True, index=positions, columns=[a.name for a in actions]),
        improvement=pnl.copy(),
        features=feat,
        weights={"f1": 1.0},
    )
    res_planted = evaluate_quantile(
        planted, quantile_percent=5.0, min_history_days=60,
        bootstrap_samples=500, block_length=10, seed=7,
    )
    assert res_planted["verdict"] == "SURVIVED"
    assert res_planted["diff_vs_best_fixed_wf"]["ci_low"] > 0.0


def test_kill_test_config_and_markdown_render():
    from trade_improver.kill_test import (
        evaluate_quantile,
        load_kill_test_config,
        render_kill_test_markdown,
    )

    cfg = load_kill_test_config()
    assert cfg.feature_mode == "price_vol"
    assert cfg.quantiles_percent == (1.0, 2.0, 5.0)
    assert cfg.block_length == 20

    res = evaluate_quantile(
        _synthetic_replay(n=180, seed=5),
        quantile_percent=2.0,
        min_history_days=50,
        bootstrap_samples=300,
        block_length=10,
        seed=7,
    )
    summary = {
        "overall_verdict": res["verdict"],
        "dataset": {
            "symbol": "SPX",
            "source": "stooq",
            "loaded_days": 180,
            "loaded_start": "2022-01-03",
            "loaded_end": "2022-09-09",
            "event_mode": "event_day",
            "events_path": "event_filter/data/us_macro_events.csv",
            "average_days": 160,
            "excluded_special": 20,
            "candidate_days": 140,
            "use_scanner_filter": True,
        },
        "config": {"quantiles_percent": [2.0], "feature_mode": "price_vol",
                   "min_separation_trading_days": 20, "min_history_days": 50,
                   "min_neighbours": 5, "min_agreement": 0.5,
                   "bootstrap_samples": 300, "block_length": 10, "confidence": 0.95},
        "pricing_config": {"model": "vix_surface", "skew_slope_scale": 0.25, "smile_curvature": 0.02,
                           "half_spread_per_leg": 0.1, "reference_vol": 0.15,
                           "spread_vol_multiplier": 1.0},
        "action_count": 3,
        "results": [res],
    }
    md = render_kill_test_markdown(summary)
    assert "Verdict:" in md
    assert "Best fixed action (WF)" in md
    assert "in-sample oracle" in md
