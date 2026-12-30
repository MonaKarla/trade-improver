# SYNTHETIC illustrative sample data with a deliberately embedded pattern.
# Planted pattern: wait_2d usually helps between major events at neutral greed,
# not one trading day before an event. Not real market data or performance.
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trade_improver.condor_usecase import (
    ENRICHED_SIMILARITY_FEATURES,
    format_report,
    prepare_features,
    run_usecase,
)
from trade_improver.synthetic import (
    NEAR_OFFSET,
    SIMILARITY_WEIGHTS,
    generate_feasibility_data,
    load_feasibility_data,
)


class FeasibilityTests(unittest.TestCase):
    def test_synthetic_feasibility_between_and_near_events(self):
        data, calendar = load_feasibility_data(
            ROOT / "data" / "sample" / "feasibility_ohlcv.csv",
            ROOT / "data" / "sample" / "feasibility_events.csv",
        )
        generated, events = generate_feasibility_data()
        np.testing.assert_allclose(data["close"], generated["close"], atol=1e-8)
        self.assertEqual(len(events), len(calendar.events))
        stored = pd.read_csv(ROOT / "data" / "sample" / "feasibility_ohlcv.csv")
        self.assertTrue(stored["data_kind"].eq("SYNTHETIC_PLANTED").all())

        features = prepare_features(data, calendar=calendar)
        self.assertTrue(set(ENRICHED_SIMILARITY_FEATURES).issubset(features.columns))
        self.assertTrue(np.isfinite(features.iloc[-1][list(ENRICHED_SIMILARITY_FEATURES)]).all())
        self.assertGreater(SIMILARITY_WEIGHTS["days_to_next_event"], SIMILARITY_WEIGHTS["greed_index"])

        kwargs = dict(n_similar=50, years=5, calendar=calendar, similarity_weights=SIMILARITY_WEIGHTS)
        between = run_usecase(data, **kwargs)
        self.assertEqual(between.decision.name, "wait_2d")
        table = between.table.set_index("action")
        self.assertGreaterEqual(table.loc["wait_2d", "beat_unchanged"], 0.80)
        self.assertLessEqual(table.loc["wait_2d", "beat_unchanged"], 0.95)
        self.assertGreater(table.loc["wait_2d", "mean_pnl"], table.loc["unchanged", "mean_pnl"])

        near_i = next(
            i for i in range(len(data) - 1, -1, -1)
            if features["days_since_event"].iloc[i] == NEAR_OFFSET
            and 35 <= features["greed_index"].iloc[i] <= 65
        )
        near = run_usecase(data.iloc[:near_i + 1], **kwargs)
        near_table = near.table.set_index("action")
        self.assertLess(near_table.loc["wait_2d", "beat_unchanged"], 0.50)
        self.assertTrue(all(i <= near_i - 12 for i, _ in near.similar))

        report = format_report(
            data, between, "synthetic test", synthetic=True, similarity_weights=SIMILARITY_WEIGHTS
        )
        self.assertIn("SYNTHETIC", report)
        self.assertNotIn("REAL historical data", report)


if __name__ == "__main__":
    unittest.main()
