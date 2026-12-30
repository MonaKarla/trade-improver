import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from trade_improver.actions import UNCHANGED, Action
from trade_improver.condor_usecase import (
    WING_WIDTH,
    build_condor,
    prepare_features,
    run_usecase,
    scan_condor,
    simulate_entry_shift,
    with_iv_proxy,
)
from trade_improver.data import load_ohlcv


class CondorUseCaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_ohlcv(ROOT / "data" / "sample" / "synthetic_ohlcv.csv")

    def test_condor_structure(self):
        features = prepare_features(self.data)
        data = with_iv_proxy(self.data, features)
        day = len(data) - 1
        signal = build_condor(data, features, day)
        legs = signal.trade.legs
        self.assertEqual([leg.quantity for leg in legs], [1, -1, -1, 1])
        self.assertEqual([leg.kind for leg in legs], ["put", "put", "call", "call"])
        self.assertAlmostEqual(legs[1].strike - legs[0].strike, WING_WIDTH)
        self.assertAlmostEqual(legs[3].strike - legs[2].strike, WING_WIDTH)
        self.assertLess(legs[1].strike, signal.spot)
        self.assertGreater(legs[2].strike, signal.spot)
        self.assertGreater(signal.credit, 0.0)
        self.assertEqual(signal.trade.side, "credit")

    def test_shift_simulation_and_similar_days(self):
        features = prepare_features(self.data)
        data = with_iv_proxy(self.data, features)
        signal = build_condor(data, features, 100)
        pnl, filled = simulate_entry_shift(data, signal, UNCHANGED)
        self.assertTrue(filled)
        self.assertIsInstance(pnl, float)
        shifted, _ = simulate_entry_shift(data, signal, Action(strike_steps=1))
        self.assertNotEqual(pnl, shifted)

        result = run_usecase(self.data, n_similar=20, years=5)
        last = len(self.data) - 1
        self.assertTrue(all(i < last for i, _ in result.similar))
        self.assertEqual(len(result.similar), 20)
        self.assertIn("unchanged", set(result.table["action"]))
        self.assertIsNotNone(result.decision)
        # The scanner can reject a day: a strongly trending stretch is filtered out.
        rejected = [
            i for i in range(60, len(data))
            if scan_condor(data, features, i) is None
        ]
        accepted = [
            i for i in range(60, len(data))
            if scan_condor(data, features, i) is not None
        ]
        self.assertTrue(accepted)
        for i in rejected:
            row = features.iloc[i]
            self.assertTrue(
                not (0.08 <= row["vol_20d"] <= 0.30) or abs(row["return_20d"]) > 0.06
            )


if __name__ == "__main__":
    unittest.main()
