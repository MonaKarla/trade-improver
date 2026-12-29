import sys
import unittest
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

import numpy as np
import pandas as pd

from demo import toy_base_model
from trade_improver.actions import (
    UNCHANGED, Action, Leg, Stage, Trade, apply_action, enumerate_actions,
)
from trade_improver.analogues import AnalogueMatcher, AnalogueStore
from trade_improver.backtest import FINAL_EXIT, run_walk_forward
from trade_improver.data import Event, MarketCalendar, load_ohlcv, ticks_to_daily_imbalance
from trade_improver.pricing import limit_fills, quote_order
from trade_improver.sentiment import grok_sentiment
from trade_improver.state import FEATURE_NAMES, build_state


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_ohlcv(ROOT / "data" / "sample" / "synthetic_ohlcv.csv")

    def test_actions_and_transformations(self):
        actions = enumerate_actions()
        self.assertEqual(len(actions), 27)
        self.assertEqual(actions[0], UNCHANGED)
        seed = Trade(
            (Leg("put", 85, -1), Leg("put", 75, 1)),
            pd.Timestamp("2024-03-01"),
            1.85,
            side="credit",
        )
        changed = apply_action(seed, Action(delay=1, limit_steps=1, strike_steps=-1))
        self.assertEqual([leg.strike for leg in changed.legs], [80, 70])
        self.assertAlmostEqual(changed.limit_price, 1.95)
        self.assertEqual(changed.delay, 1)
        single = apply_action(seed, Action(strike_steps=1, leg_index=1))
        self.assertEqual([leg.strike for leg in single.legs], [85, 80])
        self.assertTrue(all(a.strike_steps == 0 for a in enumerate_actions(Stage.EXIT)))

    def test_limit_fills(self):
        seed = toy_base_model(self.data.iloc[:21])
        buy = replace(seed, side="debit", limit_price=2.0)
        sell = replace(seed, side="credit", limit_price=2.0)
        self.assertTrue(limit_fills(buy, -1.9))
        self.assertFalse(limit_fills(buy, -2.1))
        self.assertTrue(limit_fills(sell, 2.1))
        self.assertFalse(limit_fills(sell, 1.9))

    def test_state_is_point_in_time(self):
        seed = toy_base_model(self.data.iloc[:21])
        date = self.data.index[20]
        event = Event(date + pd.Timedelta(days=2), date + pd.Timedelta(days=1), "unknown")
        original = build_state(self.data, 20, seed.legs, seed.expiration)
        changed = self.data.copy()
        changed.iloc[21:, changed.columns.get_loc("close")] *= 2
        later = build_state(
            changed, 20, seed.legs, seed.expiration, MarketCalendar(events=(event,))
        )
        np.testing.assert_array_equal(original, later)

    def test_walk_forward_does_not_use_future_data(self):
        class RecordingMatcher(AnalogueMatcher):
            def __init__(self):
                super().__init__(k=8)
                self.log = []

            def choose(self, store, state, actions, **kwargs):
                decision_index = kwargs["decision_index"]
                for p in store.profiles:
                    assert p.available_index < decision_index
                decision = super().choose(store, state, actions, **kwargs)
                self.log.append((decision_index, kwargs["stage"], state.copy(), decision))
                return decision

        full = RecordingMatcher()
        result = run_walk_forward(self.data.iloc[:90], toy_base_model, matcher=full)
        short = RecordingMatcher()
        run_walk_forward(self.data.iloc[:70], toy_base_model, matcher=short)

        # The shorter run omits signals without a full horizon, but common
        # decisions before that must remain identical.
        common_end = 70 - FINAL_EXIT
        a = [x for x in full.log if x[0] < common_end]
        b = [x for x in short.log if x[0] < common_end]
        self.assertEqual(len(a), len(b))
        for x, y in zip(a, b):
            self.assertEqual(x[:2], y[:2])
            np.testing.assert_array_equal(x[2], y[2])
            self.assertEqual(x[3], y[3])
        self.assertEqual({p.stage for p in result.store.profiles}, set(Stage))
        self.assertTrue(any(x[3].neighbours > 0 for x in full.log))

    def test_credit_spread_pipeline(self):
        def credit_spread(history):
            date = pd.Timestamp(history.index[-1])
            from trade_improver.pricing import mark

            strike = round(float(history["close"].iloc[-1]) / 5) * 5
            legs = (Leg("put", strike, -1), Leg("put", strike - 10, 1))
            expiration = date + pd.Timedelta(days=40)
            value, _ = mark(legs, expiration, date, history.iloc[-1])
            order = quote_order(Trade(legs, expiration, 0), -value)
            return replace(order, limit_price=max(0.01, order.limit_price - 0.10))

        result = run_walk_forward(self.data.iloc[:60], credit_spread)
        self.assertGreater(int(result.trades["raw_filled"].sum()), 0)
        self.assertTrue(np.isfinite(result.trades["adjusted_pnl"]).all())

    def test_fallbacks_and_ticks(self):
        matcher = AnalogueMatcher()
        decision = matcher.choose(
            AnalogueStore(),
            np.zeros(len(FEATURE_NAMES)),
            enumerate_actions(),
            decision_index=20,
            stage=Stage.ENTRY,
            category="call:long",
        )
        self.assertEqual(decision.action, UNCHANGED)
        self.assertEqual(grok_sentiment(["headline"]), 0.0)
        ticks = pd.DataFrame(
            {
                "timestamp": ["2024-01-02 10:00", "2024-01-02 10:01", "2024-01-02 10:02"],
                "price": [100, 101, 100],
                "size": [10, 30, 10],
            }
        )
        self.assertAlmostEqual(ticks_to_daily_imbalance(ticks).iloc[0], 0.4)


if __name__ == "__main__":
    unittest.main()
