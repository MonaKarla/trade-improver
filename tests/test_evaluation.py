"""Tests for the baseline and significance comparison."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from trade_improver.backtest import FINAL_EXIT  # noqa: E402
from trade_improver.data import load_ohlcv  # noqa: E402
from trade_improver.evaluation import (  # noqa: E402
    block_bootstrap_means,
    compare_rules,
    format_comparison,
    paired_comparison,
)
from trade_improver.walk_forward import run_walk_forward_eval  # noqa: E402

DATA = ROOT / "data" / "sample" / "feasibility_ohlcv.csv"
SMALL = dict(train_days=250, test_days=63, gap_days=FINAL_EXIT)


class BootstrapTests(unittest.TestCase):
    def test_constant_series_has_constant_bootstrap_means(self):
        boots = block_bootstrap_means(np.full(50, 2.5), samples=200, block_length=9)
        self.assertTrue(np.allclose(boots, 2.5))

    def test_block_length_one_matches_iid_scale(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=400)
        boots = block_bootstrap_means(x, samples=3000, block_length=1)
        self.assertAlmostEqual(boots.std(), x.std() / np.sqrt(len(x)), delta=0.01)

    def test_seeded_and_reproducible(self):
        x = np.arange(100, dtype=float)
        a = block_bootstrap_means(x, samples=100, block_length=5, seed=3)
        b = block_bootstrap_means(x, samples=100, block_length=5, seed=3)
        self.assertTrue(np.array_equal(a, b))

    def test_empty_series_is_rejected(self):
        with self.assertRaises(ValueError):
            block_bootstrap_means(np.array([]))


class PairedTests(unittest.TestCase):
    def test_identical_series_show_no_difference(self):
        x = np.linspace(-1, 1, 60)
        c = paired_comparison(x, x, samples=500)
        self.assertEqual(c["mean_diff"], 0.0)
        self.assertEqual(c["wilcoxon_p"], 1.0)
        self.assertEqual(c["sign_p"], 1.0)
        self.assertEqual(c["tie"], 1.0)

    def test_consistent_advantage_is_detected(self):
        rng = np.random.default_rng(1)
        b = rng.normal(size=300)
        a = b + 0.5 + rng.normal(scale=0.1, size=300)
        c = paired_comparison(a, b, samples=1000)
        self.assertGreater(c["ci_low"], 0.0)
        self.assertLess(c["wilcoxon_p"], 0.001)
        self.assertLess(c["sign_p"], 0.001)
        self.assertGreater(c["improver_better"], 0.95)


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_walk_forward_eval(load_ohlcv(DATA), **SMALL)
        cls.cmp = compare_rules(cls.result, samples=500)

    def test_rules_and_baselines_present(self):
        self.assertEqual(
            list(self.cmp.rules["rule"]),
            ["improver", "unchanged", "always_strike_up", "always_wait_1d",
             "random_shift", "random_shift_expected"],
        )
        self.assertNotIn("improver", set(self.cmp.paired_all["baseline"]))

    def test_improver_row_matches_walk_forward_summary(self):
        row = self.cmp.rules.set_index("rule").loc["improver"]
        s = self.result.summary
        self.assertAlmostEqual(row["mean_pnl"], s["mean_chosen"], places=12)
        self.assertAlmostEqual(row["beat_unchanged"], s["beat"], places=12)
        up = self.cmp.rules.set_index("rule").loc["always_strike_up"]
        self.assertAlmostEqual(up["beat_unchanged"], s["fixed"]["strike_up"]["beat"], places=12)

    def test_paired_difference_is_difference_of_means(self):
        rules = self.cmp.rules.set_index("rule")["mean_pnl"]
        for r in self.cmp.paired_all.itertuples():
            self.assertAlmostEqual(r.mean_diff, rules["improver"] - rules[r.baseline], places=12)
        self.assertTrue((self.cmp.paired_all["ci_low"] <= self.cmp.paired_all["mean_diff"]).all())
        self.assertTrue((self.cmp.paired_all["mean_diff"] <= self.cmp.paired_all["ci_high"]).all())

    def test_spaced_subsample_is_smaller(self):
        n_all = self.cmp.paired_all["n"].iloc[0]
        n_spaced = self.cmp.paired_spaced["n"].iloc[0]
        self.assertLess(n_spaced, n_all)
        self.assertEqual(n_spaced, len(range(0, n_all, 9)))

    def test_future_prices_do_not_change_earlier_comparisons(self):
        data = load_ohlcv(DATA)
        base = compare_rules(self.result, samples=200).outcomes
        cut = data.index[int(self.result.decisions["day"].iloc[len(self.result.decisions) // 2])]
        changed = data.copy()
        mask = changed.index > cut
        changed.loc[mask, ["open", "high", "low", "close"]] *= 1.2
        other = compare_rules(run_walk_forward_eval(changed, **SMALL), samples=200).outcomes
        # A trade signaled on the cut day closes DEFAULT_EXIT trading days later,
        # so only signals whose trades closed by the cut can be compared.
        from trade_improver.backtest import DEFAULT_EXIT

        closed_by = data.index[int(self.result.decisions["day"].iloc[len(self.result.decisions) // 2])
                               - DEFAULT_EXIT]
        cols = ["improver", "unchanged", "always_strike_up", "always_wait_1d"]
        a = base.loc[base.index <= closed_by, cols]
        b = other.loc[other.index <= closed_by, cols]
        self.assertGreater(len(a), 0)
        self.assertTrue(np.allclose(a.to_numpy(), b.to_numpy()))

    def test_format_lists_every_rule(self):
        text = format_comparison(self.cmp, "TITLE")
        for name in self.cmp.rules["rule"]:
            self.assertIn(name, text)
        self.assertIn("spaced subsample", text)


if __name__ == "__main__":
    unittest.main()
