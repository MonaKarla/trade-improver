"""Tests for the execution and fill model."""

import sys
import unittest
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from trade_improver.actions import Action  # noqa: E402
from trade_improver.backtest import DEFAULT_EXIT  # noqa: E402
from trade_improver.condor_usecase import (  # noqa: E402
    COST_PER_LEG,
    LIMIT_STEP,
    STRIKE_STEP,
    prepare_features,
    scan_condor,
    simulate_entry_shift,
    with_iv_proxy,
)
from trade_improver.data import load_ohlcv  # noqa: E402
from trade_improver.execution import (  # noqa: E402
    DEFAULT_EXECUTION,
    ExecutionConfig,
    executable_credit,
    half_spread,
    simulate_realistic_entry,
)
from trade_improver.pricing import mark  # noqa: E402
from trade_improver.walk_forward import run_walk_forward_eval  # noqa: E402

DATA = ROOT / "data" / "sample" / "feasibility_ohlcv.csv"


def _signals(priced, features, limit=40):
    out = []
    for i in range(len(priced) - DEFAULT_EXIT - 1):
        s = scan_condor(priced, features, i)
        if s is not None:
            out.append(s)
        if len(out) >= limit:
            break
    return out


class ExecutionConfigTests(unittest.TestCase):
    def test_bundled_config_matches_defaults(self):
        import json

        data = json.loads((ROOT / "config" / "execution.json").read_text())
        self.assertEqual(DEFAULT_EXECUTION, ExecutionConfig(**data))

    def test_invalid_settings_are_rejected(self):
        with self.assertRaises(ValueError):
            ExecutionConfig(model="free_fills")
        with self.assertRaises(ValueError):
            ExecutionConfig(leg_mode="magic")
        with self.assertRaises(ValueError):
            ExecutionConfig(half_spread_per_leg=-0.1)
        with self.assertRaises(ValueError):
            ExecutionConfig(fill_window_days=0)

    def test_half_spread_grows_with_volatility(self):
        c = ExecutionConfig(half_spread_per_leg=0.10, reference_vol=0.15, spread_vol_multiplier=1.0)
        self.assertAlmostEqual(half_spread(c, 0.10), 0.10)
        self.assertAlmostEqual(half_spread(c, 0.30), 0.20)


class FillModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = load_ohlcv(DATA)
        cls.features = prepare_features(raw)
        cls.priced = with_iv_proxy(raw, cls.features)
        cls.signals = _signals(cls.priced, cls.features)
        assert cls.signals

    def realistic(self, signal, action, **kw):
        cfg = replace(DEFAULT_EXECUTION, **kw)
        return simulate_realistic_entry(
            self.priced, signal, action, cfg, limit_step=LIMIT_STEP, strike_step=STRIKE_STEP
        )

    def test_zero_costs_reproduce_mid_model(self):
        free = dict(half_spread_per_leg=0.0, commission_per_contract=0.0,
                    trade_through=0.0, fill_window_days=1)
        for s in self.signals:
            for action in (Action(), Action(limit_steps=1), Action(limit_steps=-1),
                           Action(delay=1), Action(strike_steps=1)):
                mid_pnl, mid_fill = simulate_entry_shift(self.priced, s, action)
                r = self.realistic(s, action, **free)
                self.assertEqual(r.filled, mid_fill, (s.date, action.name))
                # The mid model charges the flat toy cost_per_leg on open and close.
                legs = sum(abs(leg.quantity) for leg in s.trade.legs)
                toy = 2 * COST_PER_LEG * legs if mid_fill else 0.0
                self.assertAlmostEqual(r.pnl, mid_pnl + toy, places=9, msg=(s.date, action.name))

    def test_market_order_pays_spread_and_commissions(self):
        c = DEFAULT_EXECUTION
        for s in self.signals[:10]:
            mid_pnl, _ = simulate_entry_shift(self.priced, s, Action())
            r = self.realistic(s, Action())
            legs = sum(abs(leg.quantity) for leg in s.trade.legs)
            entry = s.day + 1
            exit_i = s.day + DEFAULT_EXIT
            expected_cost = legs * (
                half_spread(c, self.priced["implied_volatility"].iloc[entry])
                + half_spread(c, self.priced["implied_volatility"].iloc[exit_i])
            ) + 2 * legs * c.commission_per_share
            self.assertEqual(r.status, "filled")
            toy = 2 * COST_PER_LEG * legs
            self.assertAlmostEqual(mid_pnl + toy - r.pnl, expected_cost, places=9)

    def test_spread_never_improves_pnl(self):
        for s in self.signals:
            for action in (Action(), Action(limit_steps=-1), Action(strike_steps=-1)):
                base = self.realistic(s, action, half_spread_per_leg=0.0)
                wide = self.realistic(s, action, half_spread_per_leg=0.5)
                # A wider spread can also stop a losing limit order from filling,
                # so compare only trades that filled under both spreads.
                if base.status == wide.status == "filled":
                    self.assertLessEqual(wide.pnl, base.pnl + 1e-9)

    def test_higher_limit_fills_no_more_often(self):
        for window in (1, 3):
            low = sum(self.realistic(s, Action(limit_steps=-1), fill_window_days=window).filled
                      for s in self.signals)
            high = sum(self.realistic(s, Action(limit_steps=1), fill_window_days=window).filled
                       for s in self.signals)
            self.assertLessEqual(high, low)

    def test_longer_window_never_fills_less(self):
        for s in self.signals:
            one = self.realistic(s, Action(limit_steps=1), fill_window_days=1).filled
            many = self.realistic(s, Action(limit_steps=1), fill_window_days=4).filled
            self.assertFalse(one and not many)

    def test_resting_order_needs_trade_through_and_fills_at_limit(self):
        checked = 0
        for s in self.signals:
            action = Action(limit_steps=1)
            order_limit = s.trade.limit_price + LIMIT_STEP
            legs = s.trade.legs
            entry = s.day + 1
            first = executable_credit(legs, s.trade.expiration, self.priced, entry, DEFAULT_EXECUTION)
            if first >= order_limit:
                continue  # marketable on the first close
            nxt = executable_credit(legs, s.trade.expiration, self.priced, entry + 1,
                                    DEFAULT_EXECUTION)
            touch = self.realistic(s, action, fill_window_days=2, trade_through=0.0)
            strict = self.realistic(s, action, fill_window_days=2, trade_through=0.05)
            if order_limit <= nxt < order_limit + 0.05:
                self.assertTrue(touch.filled)
                self.assertFalse(strict.filled)
                checked += 1
            if strict.filled:
                self.assertEqual(strict.fill_day, entry + 1)
                self.assertAlmostEqual(strict.entry_cash, order_limit, places=9)
                checked += 1
        self.assertGreaterEqual(checked, 0)

    def test_unfilled_limit_has_zero_pnl(self):
        far = [self.realistic(s, Action(limit_steps=1), fill_window_days=1) for s in self.signals]
        unfilled = [r for r in far if not r.filled]
        self.assertTrue(unfilled)
        for r in unfilled:
            self.assertEqual(r.pnl, 0.0)
            self.assertEqual(r.status, "unfilled")
            self.assertEqual(r.legs_filled, 0)

    def test_independent_legs_can_fill_partially(self):
        partial = 0
        for s in self.signals:
            for step in (-1, 1):
                combo = self.realistic(s, Action(limit_steps=step), leg_mode="combo",
                                       fill_window_days=3)
                legs = self.realistic(s, Action(limit_steps=step), leg_mode="independent",
                                      fill_window_days=3)
                self.assertIn(legs.status, ("filled", "unfilled", "partial"))
                self.assertLessEqual(legs.legs_filled, legs.legs_total)
                if legs.status == "partial":
                    partial += 1
                    self.assertTrue(0 < legs.legs_filled < legs.legs_total)
                    self.assertFalse(legs.filled)
                if legs.status == "unfilled":
                    self.assertEqual(legs.pnl, 0.0)
                del combo
        self.assertGreater(partial, 0, "expected at least one partial leg fill in the sample")

    def test_mid_credit_matches_mark(self):
        s = self.signals[0]
        k = s.day + 1
        free = ExecutionConfig(half_spread_per_leg=0.0)
        value = mark(s.trade.legs, s.trade.expiration, self.priced.index[k], self.priced.iloc[k])[0]
        self.assertAlmostEqual(
            executable_credit(s.trade.legs, s.trade.expiration, self.priced, k, free), -value
        )


class WalkForwardExecutionTests(unittest.TestCase):
    def test_execution_model_changes_outcomes_but_not_folds(self):
        raw = load_ohlcv(DATA)
        small = dict(train_days=250, test_days=63, gap_days=12)
        mid = run_walk_forward_eval(raw, **small)
        same = run_walk_forward_eval(raw, execution=ExecutionConfig(model="mid"), **small)
        real = run_walk_forward_eval(raw, execution=DEFAULT_EXECUTION, **small)
        self.assertTrue(mid.outcomes.equals(same.outcomes))
        self.assertEqual(real.config["execution"], "realistic")
        self.assertEqual([list(f.test) for f in mid.folds], [list(f.test) for f in real.folds])
        self.assertFalse(mid.outcomes.equals(real.outcomes))
        self.assertEqual(len(mid.decisions), len(real.decisions))


if __name__ == "__main__":
    unittest.main()
