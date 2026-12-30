import sys
import tempfile
import unittest
from dataclasses import replace
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # top-level scanner/ package

from scanner import (  # noqa: E402
    BEAR_CALL,
    BULL_PUT,
    ChainRow,
    MarketContext,
    ScanConfig,
    SyntheticChainProvider,
    TosCsvProvider,
    find_spreads,
    prob_otm_from_delta,
    rank_candidates,
    scan,
    size_position,
)

EXP = date(2027, 1, 29)


def leg(right, strike, bid, ask, delta, oi=5000, vol=500, und="TEST", spot=100.0, dte=31, exp=EXP):
    return ChainRow(
        underlying=und, underlying_price=spot, expiration=exp, dte=dte, right=right,
        strike=strike, bid=bid, ask=ask, mid=round((bid + ask) / 2, 4), delta=delta,
        iv=0.2, open_interest=oi, volume=vol,
    )


def put_chain():
    # Bull put: sell 95 put, buy 90 put.
    return [
        leg("put", 95, 1.20, 1.24, -0.20),
        leg("put", 90, 0.50, 0.54, -0.10),
        leg("put", 105, 6.00, 6.04, -0.80),  # ITM put, must never be a short leg
    ]


def call_chain():
    # Bear call: sell 105 call, buy 110 call.
    return [
        leg("call", 105, 1.20, 1.24, 0.20),
        leg("call", 110, 0.50, 0.54, 0.10),
        leg("call", 95, 6.00, 6.04, 0.80),  # ITM call
    ]


LOOSE = ScanConfig(wing_widths=(5.0,))


class ProbabilityTests(unittest.TestCase):
    def test_delta_to_prob_otm(self):
        self.assertAlmostEqual(prob_otm_from_delta(-0.20), 0.80)
        self.assertAlmostEqual(prob_otm_from_delta(0.25), 0.75)
        self.assertAlmostEqual(prob_otm_from_delta(0.0), 1.0)

    def test_short_delta_above_threshold_rejected(self):
        rows = [leg("put", 95, 1.20, 1.24, -0.26), leg("put", 90, 0.50, 0.54, -0.10)]
        self.assertEqual(find_spreads(rows, LOOSE), [])
        rows = [leg("put", 95, 1.20, 1.24, -0.25), leg("put", 90, 0.50, 0.54, -0.10)]
        self.assertEqual(len(find_spreads(rows, LOOSE)), 1)  # exactly 0.75 passes


class ClassificationTests(unittest.TestCase):
    def test_bull_put_strike_ordering(self):
        found = find_spreads(put_chain(), LOOSE)
        self.assertEqual(len(found), 1)
        c = found[0]
        self.assertEqual(c.spread_type, BULL_PUT)
        self.assertEqual(c.short_strike, 95)
        self.assertEqual(c.long_strike, 90)
        self.assertLess(c.long_strike, c.short_strike)
        self.assertLess(c.short_strike, c.underlying_price)

    def test_bear_call_strike_ordering(self):
        found = find_spreads(call_chain(), LOOSE)
        self.assertEqual(len(found), 1)
        c = found[0]
        self.assertEqual(c.spread_type, BEAR_CALL)
        self.assertEqual(c.short_strike, 105)
        self.assertEqual(c.long_strike, 110)
        self.assertGreater(c.long_strike, c.short_strike)
        self.assertGreater(c.short_strike, c.underlying_price)

    def test_both_types_from_synthetic(self):
        types = {c.spread_type for c in scan(SyntheticChainProvider())}
        self.assertEqual(types, {BULL_PUT, BEAR_CALL})

    def test_expiration_and_dte_window(self):
        for c in scan(SyntheticChainProvider()):
            self.assertTrue(15 <= c.dte <= 40)
            self.assertEqual((c.expiration - date(2026, 12, 29)).days, c.dte)
            self.assertTrue(80 <= c.underlying_price <= 250)


class CreditTests(unittest.TestCase):
    def test_credit_and_max_risk(self):
        c = find_spreads(put_chain(), LOOSE)[0]
        self.assertAlmostEqual(c.natural_credit, 1.20 - 0.54)
        self.assertAlmostEqual(c.mid_credit, 1.22 - 0.52)
        self.assertAlmostEqual(c.net_credit, 0.66)
        self.assertAlmostEqual(c.max_risk_per_spread, (5.0 - 0.66) * 100)

    def test_credit_filter_strict(self):
        # natural credit exactly 0.60 is rejected; 0.61 passes.
        rows = [leg("put", 95, 1.10, 1.14, -0.20), leg("put", 90, 0.46, 0.50, -0.10)]
        self.assertEqual(find_spreads(rows, LOOSE), [])
        rows = [leg("put", 95, 1.11, 1.15, -0.20), leg("put", 90, 0.46, 0.50, -0.10)]
        self.assertEqual(len(find_spreads(rows, LOOSE)), 1)

    def test_mid_basis(self):
        rows = [leg("put", 95, 1.08, 1.16, -0.20), leg("put", 90, 0.46, 0.50, -0.10)]
        self.assertEqual(find_spreads(rows, LOOSE), [])  # natural 0.58
        found = find_spreads(rows, replace(LOOSE, credit_basis="mid"))  # mid 0.64
        self.assertEqual(len(found), 1)


class LiquidityTests(unittest.TestCase):
    def test_low_open_interest_rejected(self):
        rows = [leg("put", 95, 1.20, 1.24, -0.20), leg("put", 90, 0.50, 0.54, -0.10, oi=100)]
        self.assertEqual(find_spreads(rows, LOOSE), [])

    def test_low_volume_rejected(self):
        rows = [leg("put", 95, 1.20, 1.24, -0.20, vol=10), leg("put", 90, 0.50, 0.54, -0.10)]
        self.assertEqual(find_spreads(rows, LOOSE), [])

    def test_wide_bid_ask_rejected(self):
        rows = [leg("call", 105, 2.00, 2.60, 0.20), leg("call", 110, 0.50, 0.54, 0.10)]
        self.assertEqual(find_spreads(rows, LOOSE), [])

    def test_cheap_wing_with_tight_absolute_spread_passes(self):
        # 0.04 wide on a 0.12 mid is 33% but only four ticks: passes the absolute limit.
        rows = [leg("put", 95, 0.80, 0.82, -0.20), leg("put", 90, 0.10, 0.14, -0.05)]
        self.assertEqual(len(find_spreads(rows, LOOSE)), 1)


class SizingTests(unittest.TestCase):
    def test_clamp_high(self):
        raw, n, total = size_position(439.0, ScanConfig())
        self.assertEqual((raw, n), (9, 4))
        self.assertAlmostEqual(total, 1756.0)

    def test_clamp_low(self):
        raw, n, total = size_position(2000.0, ScanConfig())
        self.assertEqual((raw, n), (2, 3))
        self.assertAlmostEqual(total, 6000.0)

    def test_within_range_unchanged(self):
        self.assertEqual(size_position(1000.0, ScanConfig())[:2], (4, 4))
        self.assertEqual(size_position(1300.0, ScanConfig())[:2], (3, 3))

    def test_candidate_sizing(self):
        c = find_spreads(put_chain(), LOOSE)[0]
        self.assertEqual(c.raw_contracts, round(4000 / c.max_risk_per_spread))
        self.assertTrue(3 <= c.contracts <= 4)
        self.assertAlmostEqual(c.total_risk, c.contracts * c.max_risk_per_spread)


class RankingTests(unittest.TestCase):
    def test_mini_index_boost(self):
        rows = put_chain() + [
            replace(r, underlying="IWM") for r in put_chain()
        ]
        ranked = rank_candidates(find_spreads(rows, LOOSE))
        self.assertEqual(ranked[0].underlying, "IWM")

    def test_context_tilts_direction(self):
        rows = put_chain() + call_chain()
        base = find_spreads(rows, LOOSE)
        bullish = rank_candidates(base, context=MarketContext(small_vs_large_rel_strength=0.05))
        bearish = rank_candidates(base, context=MarketContext(put_call_ratio=1.1))
        self.assertEqual(bullish[0].spread_type, BULL_PUT)
        self.assertEqual(bearish[0].spread_type, BEAR_CALL)
        self.assertEqual(MarketContext().bias(), 0.0)


class ProviderTests(unittest.TestCase):
    def test_synthetic_deterministic(self):
        a = SyntheticChainProvider(seed=1).rows()
        b = SyntheticChainProvider(seed=1).rows()
        self.assertEqual(a, b)
        self.assertNotEqual(a, SyntheticChainProvider(seed=2).rows())
        self.assertTrue(SyntheticChainProvider.is_synthetic)

    def test_tos_flat_csv(self):
        text = (
            "underlying,underlying_price,expiration,right,strike,bid,ask,delta,open_interest,volume\n"
            "TEST,100,2027-01-29,PUT,95,1.20,1.24,-0.20,5000,500\n"
            "TEST,100,2027-01-29,put,90,0.50,0.54,-0.10,4000,300\n"
            "TEST,100,2027-01-29,call,105,1.20,1.24,0.20,5000,500\n"
        )
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "flat.csv"
            p.write_text(text)
            prov = TosCsvProvider(p, as_of=date(2026, 12, 29))
            rows = prov.rows()
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0].right, "put")
        self.assertEqual(rows[0].dte, 31)
        self.assertAlmostEqual(rows[0].mid, 1.22)
        self.assertFalse(prov.is_synthetic)
        self.assertEqual(len(find_spreads(rows, LOOSE)), 1)

    def test_tos_grid_csv(self):
        text = (
            "Underlying,TEST\n"
            "Last,100.00\n"
            ",CALLS,,,,,,PUTS\n"
            "Exp,Delta,Open.Int,Volume,Bid,Ask,Strike,Bid,Ask,Volume,Open.Int,Delta\n"
            "29 JAN 27,(31) 31,,,,,,,,,,\n"
            ",0.20,5000,500,1.20,1.24,105,0.10,0.12,50,800,-0.03\n"
            ",0.10,4000,300,0.50,0.54,110,0.02,0.04,20,300,-0.01\n"
            ",0.80,9000,900,6.00,6.04,95,1.20,1.24,500,5000,-0.20\n"
            ",0.95,9000,900,10.0,10.04,90,0.50,0.54,300,4000,-0.10\n"
        )
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "grid.csv"
            p.write_text(text)
            rows = TosCsvProvider(p, as_of=date(2026, 12, 29)).rows()
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(r.underlying == "TEST" and r.underlying_price == 100 for r in rows))
        self.assertTrue(all(r.expiration == EXP and r.dte == 31 for r in rows))
        found = find_spreads(rows, LOOSE)
        kinds = {(c.spread_type, c.short_strike, c.long_strike) for c in found}
        self.assertIn((BULL_PUT, 95, 90), kinds)
        self.assertIn((BEAR_CALL, 105, 110), kinds)


if __name__ == "__main__":
    unittest.main()
