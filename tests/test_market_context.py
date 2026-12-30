# SIMULATED market context: artificial values used to test wiring only.
import subprocess
import sys
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from market_context import (  # noqa: E402
    CONTEXT_FEATURES,
    SIMULATED_CONTEXT_BANNER,
    MarketContextProvider,
    MarketContextSnapshot,
    SimulatedMarketContextProvider,
    attach_context_features,
    context_similarity_weights,
    to_scanner_context,
)
from scanner import MarketContext, SyntheticChainProvider, scan  # noqa: E402
from trade_improver.condor_usecase import prepare_features, run_usecase  # noqa: E402
from trade_improver.synthetic import SIMILARITY_WEIGHTS, load_feasibility_data  # noqa: E402

DAY = date(2026, 12, 29)


def snap(**kw):
    base = dict(as_of=DAY, fear_greed=50.0, small_cap_rotation=0.0,
                institutional_positioning=0.0, put_call_ratio=0.7,
                is_simulated=True, source="simulated")
    base.update(kw)
    return MarketContextSnapshot(**base)


class ProviderTests(unittest.TestCase):
    def test_deterministic_same_seed(self):
        a = SimulatedMarketContextProvider(seed=1)
        b = SimulatedMarketContextProvider(seed=1)
        dates = [DAY - timedelta(days=i) for i in range(30)]
        self.assertEqual(a.series(dates), b.series(dates))
        # Order of calls does not matter.
        self.assertEqual(a.snapshot(DAY), b.snapshot(DAY))

    def test_seed_and_date_change_values(self):
        a = SimulatedMarketContextProvider(seed=1).snapshot(DAY)
        b = SimulatedMarketContextProvider(seed=2).snapshot(DAY)
        c = SimulatedMarketContextProvider(seed=1).snapshot(DAY - timedelta(days=1))
        self.assertNotEqual(a.fear_greed, b.fear_greed)
        self.assertNotEqual(a.fear_greed, c.fear_greed)

    def test_ranges_and_flags(self):
        p = SimulatedMarketContextProvider()
        self.assertIsInstance(p, MarketContextProvider)
        self.assertTrue(p.is_simulated)
        for i in range(400):
            s = p.snapshot(DAY - timedelta(days=i))
            self.assertTrue(0.0 <= s.fear_greed <= 100.0)
            self.assertTrue(-1.0 <= s.small_cap_rotation <= 1.0)
            self.assertTrue(-1.0 <= s.institutional_positioning <= 1.0)
            self.assertTrue(0.4 <= s.put_call_ratio < 1.4)
            self.assertTrue(s.is_simulated)
            self.assertEqual(s.source, "simulated")

    def test_series_matches_snapshots(self):
        p = SimulatedMarketContextProvider()
        dates = [DAY, DAY - timedelta(days=3)]
        self.assertEqual(p.series(dates), [p.snapshot(d) for d in dates])
        self.assertEqual(p.snapshot(pd.Timestamp(DAY)).as_of, DAY)

    def test_snapshot_validates_ranges(self):
        with self.assertRaises(ValueError):
            snap(fear_greed=120.0)
        with self.assertRaises(ValueError):
            snap(small_cap_rotation=-1.5)
        with self.assertRaises(ValueError):
            snap(institutional_positioning=2.0)
        with self.assertRaises(ValueError):
            snap(put_call_ratio=0.0)


class ScannerIntegrationTests(unittest.TestCase):
    def test_adapter_maps_fields(self):
        s = snap(fear_greed=70.0, small_cap_rotation=0.5,
                 institutional_positioning=-0.2, put_call_ratio=0.9)
        ctx = to_scanner_context(s)
        self.assertEqual(ctx.greed_fear, 70.0)
        self.assertAlmostEqual(ctx.small_vs_large_rel_strength, 0.025)
        self.assertEqual(ctx.put_call_ratio, 0.9)
        self.assertEqual(ctx.institutional_positioning, -0.2)

    def test_institutional_positioning_tilts_and_default_neutral(self):
        self.assertEqual(MarketContext().bias(), 0.0)
        self.assertGreater(MarketContext(institutional_positioning=0.6).bias(), 0)
        self.assertLess(MarketContext(institutional_positioning=-0.6).bias(), 0)

    def test_simulated_context_changes_ranking_only_when_used(self):
        chains = SyntheticChainProvider()
        neutral = scan(chains, context=MarketContext())
        self.assertEqual(neutral, scan(chains))
        tilted = scan(chains, context=to_scanner_context(
            snap(fear_greed=5.0, small_cap_rotation=-0.9,
                 institutional_positioning=-0.9, put_call_ratio=1.3)))
        self.assertEqual(len(neutral), len(tilted))
        self.assertNotEqual([c.score for c in neutral], [c.score for c in tilted])

    def _run(self, *args):
        return subprocess.run(
            [sys.executable, str(ROOT / "scanner" / "run_scan.py"), *args],
            capture_output=True, text=True, cwd=ROOT,
        )

    def test_cli_simulated_context_banner(self):
        r = self._run("--context", "simulated", "--top", "3")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("SIMULATED MARKET CONTEXT", r.stdout)
        self.assertGreaterEqual(r.stdout.count(SIMULATED_CONTEXT_BANNER), 2)
        self.assertIn("Market context: SIMULATED", r.stdout)

    def test_cli_default_has_no_context_banner(self):
        r = self._run("--top", "3")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("SIMULATED MARKET CONTEXT", r.stdout)
        self.assertIn("Market context: neutral (not supplied).", r.stdout)

    def test_cli_refuses_simulated_context_with_tos_csv(self):
        with tempfile.TemporaryDirectory() as d:
            csv_path = Path(d) / "chain.csv"
            csv_path.write_text("Underlying,TEST\n")
            r = self._run("--tos-csv", str(csv_path), "--context", "simulated")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("refusing --context simulated together with --tos-csv", r.stderr)
        self.assertNotIn("Candidates passing", r.stdout)


class SimilarityIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.calendar = load_feasibility_data(
            ROOT / "data" / "sample" / "feasibility_ohlcv.csv",
            ROOT / "data" / "sample" / "feasibility_events.csv",
        )

    def run_default(self, data):
        return run_usecase(data, n_similar=50, years=5, calendar=self.calendar,
                           similarity_weights=SIMILARITY_WEIGHTS)

    def test_attach_columns_and_flag(self):
        out, simulated = attach_context_features(self.data, SimulatedMarketContextProvider())
        self.assertTrue(simulated)
        for c in CONTEXT_FEATURES:
            self.assertIn(c, out.columns)
            self.assertNotIn(c, self.data.columns)
        p = SimulatedMarketContextProvider()
        first = p.snapshot(self.data.index[0].date())
        self.assertEqual(out["ctx_fear_greed"].iloc[0], first.fear_greed)
        feats = prepare_features(out, calendar=self.calendar)
        for c in CONTEXT_FEATURES:
            self.assertIn(c, feats.columns)

    def test_real_provider_flag_propagates_false(self):
        class Fixed:
            is_simulated = False
            source = "fixed-test"

            def snapshot(self, as_of):
                return snap(as_of=as_of, is_simulated=False, source=self.source)

        _, simulated = attach_context_features(self.data.iloc[:5], Fixed())
        self.assertFalse(simulated)

    def test_default_path_unchanged(self):
        feats = prepare_features(self.data, calendar=self.calendar)
        for c in CONTEXT_FEATURES:
            self.assertNotIn(c, feats.columns)
        a = self.run_default(self.data)
        b = self.run_default(self.data.copy())
        self.assertEqual(a.similar, b.similar)

    def test_context_dimension_changes_match_and_events_stay_top(self):
        weights = context_similarity_weights(SIMILARITY_WEIGHTS)
        for c in CONTEXT_FEATURES:
            self.assertEqual(weights[c], 1.0)
        self.assertGreater(weights["days_to_next_event"], max(weights[c] for c in CONTEXT_FEATURES))
        with_ctx, _ = attach_context_features(self.data, SimulatedMarketContextProvider())
        base = self.run_default(self.data)
        ctx = run_usecase(with_ctx, n_similar=50, years=5, calendar=self.calendar,
                          similarity_weights=weights)
        self.assertEqual(len(ctx.similar), 50)
        self.assertNotEqual([i for i, _ in base.similar], [i for i, _ in ctx.similar])

    def test_weights_reject_context_above_events(self):
        with self.assertRaises(ValueError):
            context_similarity_weights(SIMILARITY_WEIGHTS, context_weight=100.0)
        with self.assertRaises(ValueError):
            context_similarity_weights(SIMILARITY_WEIGHTS, context_weight=0.0)

    def test_example_runs(self):
        r = subprocess.run(
            [sys.executable, str(ROOT / "examples" / "market_context_demo.py")],
            capture_output=True, text=True, cwd=ROOT,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("SIMULATED MARKET CONTEXT", r.stdout)
        self.assertIn("SCANNER", r.stdout)
        self.assertIn("TRADE IMPROVER", r.stdout)


if __name__ == "__main__":
    unittest.main()
