"""Tests for the walk-forward out-of-sample evaluation."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from trade_improver.backtest import DEFAULT_EXIT, FINAL_EXIT  # noqa: E402
from trade_improver.data import load_ohlcv  # noqa: E402
from trade_improver.walk_forward import (  # noqa: E402
    assert_no_look_ahead,
    make_folds,
    run_walk_forward_eval,
)

DATA = ROOT / "data" / "sample" / "feasibility_ohlcv.csv"
SMALL = dict(train_days=250, test_days=63, gap_days=FINAL_EXIT)


class FoldTests(unittest.TestCase):
    def test_rolling_folds_are_ordered_and_gapped(self):
        folds = make_folds(1000, mode="rolling", train_days=300, test_days=50, gap_days=12)
        self.assertGreater(len(folds), 1)
        for f in folds:
            self.assertEqual(len(f.train), 300)
            self.assertLess(f.train[-1] + 12, f.test[0])
            self.assertTrue((f.train < f.test[0]).all())
        for a, b in zip(folds, folds[1:]):
            self.assertEqual(b.test[0], a.test[-1] + 1)
        self.assertEqual(folds[-1].test[-1], 999)

    def test_expanding_folds_grow(self):
        folds = make_folds(1000, mode="expanding", train_days=300, test_days=50, gap_days=12)
        lengths = [len(f.train) for f in folds]
        self.assertEqual(lengths, sorted(lengths))
        self.assertGreater(lengths[-1], lengths[0])
        self.assertTrue(all(f.train[0] == 0 for f in folds))
        self.assertGreaterEqual(lengths[0], 300)

    def test_bad_settings_rejected(self):
        with self.assertRaises(ValueError):
            make_folds(100, train_days=300)
        with self.assertRaises(ValueError):
            make_folds(1000, mode="sideways")


class WalkForwardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_ohlcv(DATA)
        cls.result = run_walk_forward_eval(cls.data, **SMALL)

    def test_produces_scored_test_days(self):
        dec = self.result.decisions
        self.assertGreater(len(dec), 20)
        s = self.result.summary
        self.assertEqual(s["test_signals"], len(dec))
        self.assertAlmostEqual(s["beat"] + s["worse"] + s["tie"], 1.0)
        self.assertIn("strike_up", s["fixed"])

    def test_no_look_ahead(self):
        assert_no_look_ahead(self.result)
        dec = self.result.decisions
        used = dec[~dec["skipped"]]
        self.assertTrue((used["last_analogue_day"] < used["day"]).all())
        self.assertTrue((used["last_analogue_observed"] <= used["day"]).all())

    def test_future_data_does_not_change_earlier_decisions(self):
        """Scramble prices after a cutoff; decisions on or before it must not move."""
        dec = self.result.decisions
        cutoff_pos = int(dec["day"].iloc[len(dec) // 2])
        changed = self.data.copy()
        rng = np.random.default_rng(1)
        tail = slice(cutoff_pos + 1, None)
        factor = np.exp(rng.normal(0, 0.03, len(changed) - cutoff_pos - 1)).cumprod()
        for col in ("open", "high", "low", "close"):
            changed.iloc[tail, changed.columns.get_loc(col)] *= factor
        other = run_walk_forward_eval(changed, **SMALL)
        a = dec[dec["day"] <= cutoff_pos].set_index("day")
        b = other.decisions[other.decisions["day"] <= cutoff_pos].set_index("day")
        self.assertEqual(list(a.index), list(b.index))
        self.assertEqual(list(a["chosen"]), list(b["chosen"]))
        # A trade signaled on day d is closed at d + DEFAULT_EXIT, so only trades
        # fully closed by the cutoff can be compared on P&L.
        closed = a.index[a.index + DEFAULT_EXIT <= cutoff_pos]
        self.assertGreater(len(closed), 10)
        np.testing.assert_allclose(a.loc[closed, "chosen_pnl"], b.loc[closed, "chosen_pnl"])
        np.testing.assert_allclose(a.loc[closed, "unchanged_pnl"], b.loc[closed, "unchanged_pnl"])

    def test_gap_shorter_than_lifecycle_rejected(self):
        with self.assertRaises(ValueError):
            run_walk_forward_eval(self.data, train_days=250, test_days=63,
                                  gap_days=FINAL_EXIT - 1)

    def test_config_modes_are_validated(self):
        from trade_improver.walk_forward import load_walk_forward_config
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wf.json"
            path.write_text(json.dumps({"mode": "expanding"}))
            self.assertEqual(load_walk_forward_config(path)["mode"], "expanding")
            path.write_text(json.dumps({"mode": "random"}))
            with self.assertRaises(ValueError):
                load_walk_forward_config(path)
            path.write_text(json.dumps({"gap_days": 3}))
            with self.assertRaises(ValueError):
                load_walk_forward_config(path)


if __name__ == "__main__":
    unittest.main()
