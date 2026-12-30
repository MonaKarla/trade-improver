import subprocess
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from event_filter import (  # noqa: E402
    CsvEventProvider,
    Event,
    EventFilter,
    EventFilterConfig,
    AVERAGE,
    SPECIAL,
    SimulatedEventProvider,
    SpecialDayPath,
    TradeWindow,
    UnimplementedSpecialDayPath,
    bundled_macro_events,
    classify_day,
    classify_window,
    filter_candidates,
    route_windows,
)
from event_filter.impact import event_day_moves, load_close_csv  # noqa: E402
from event_filter.pipeline import (  # noqa: E402
    average_only,
    event_distance_columns,
    filter_candidate_days,
)
from scanner import SyntheticChainProvider, scan  # noqa: E402


class ModelAndProviderTests(unittest.TestCase):
    def test_event_validation_and_ticker_scope(self):
        with self.assertRaises(ValueError):
            Event(date(2026, 1, 1), "FOMC", "huge")
        e = Event("2026-01-28", "earnings", "High", "xlf")
        self.assertEqual((e.type, e.impact, e.ticker), ("EARNINGS", "high", "XLF"))
        self.assertTrue(e.applies_to("XLF"))
        self.assertFalse(e.applies_to("IWM"))
        self.assertFalse(e.applies_to(None))
        self.assertTrue(Event(date(2026, 1, 1), "FOMC").applies_to(None))

    def test_simulated_deterministic_and_flagged(self):
        a = SimulatedEventProvider(seed=3, tickers=("XLF",)).events()
        b = SimulatedEventProvider(seed=3, tickers=("XLF",)).events()
        c = SimulatedEventProvider(seed=4, tickers=("XLF",)).events()
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertTrue(all(e.is_simulated for e in a))
        self.assertTrue(any(e.type == "EARNINGS" and e.ticker == "XLF" for e in a))
        self.assertTrue(all(e.date.weekday() < 5 for e in a))

    def test_bundled_official_csv(self):
        p = bundled_macro_events()
        ev = p.events()
        self.assertFalse(p.is_simulated)
        self.assertEqual(len(ev), 203)
        dates = {(e.type, e.date) for e in ev}
        # Spot checks against federalreserve.gov and bls.gov schedule pages.
        self.assertIn(("FOMC", date(2027, 1, 27)), dates)
        self.assertIn(("FOMC", date(2026, 12, 9)), dates)
        self.assertIn(("CPI", date(2026, 12, 10)), dates)
        self.assertIn(("NFP", date(2026, 12, 4)), dates)
        self.assertIn(("CPI", date(2025, 10, 24)), dates)
        self.assertNotIn(("FOMC", date(2025, 8, 22)), dates)  # notation vote, not a meeting
        self.assertTrue(all(e.source.startswith("https://") for e in ev))

    def test_csv_provider_minimal_columns(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "e.csv"
            path.write_text("date,type\n2026-03-18,FOMC\n")
            ev = CsvEventProvider(path).events()
        self.assertEqual(ev[0].impact, "high")
        self.assertFalse(ev[0].is_simulated)


class FilterTests(unittest.TestCase):
    events = [
        Event(date(2026, 1, 14), "CPI"),
        Event(date(2026, 1, 28), "FOMC"),
        Event(date(2026, 2, 6), "NFP"),
        Event(date(2026, 2, 10), "EARNINGS", ticker="XLF"),
        Event(date(2026, 3, 18), "FOMC", impact="medium"),
    ]

    def test_strict_default_cpi_is_special(self):
        c = EventFilter(self.events).check(TradeWindow(date(2026, 1, 5), date(2026, 1, 20)))
        self.assertTrue(c.blocked)
        self.assertEqual([e.type for e in c.blocking_events], ["CPI"])

    def test_fomc_earnings_only_warns_cpi(self):
        f = EventFilter(self.events, EventFilterConfig.fomc_earnings_only())
        c = f.check(TradeWindow(date(2026, 1, 5), date(2026, 1, 20)))
        self.assertFalse(c.blocked)
        self.assertEqual([e.type for e in c.warnings], ["CPI"])
        c = f.check(TradeWindow(date(2026, 1, 5), date(2026, 1, 30)))
        self.assertTrue(c.blocked)
        self.assertEqual([e.label() for e in c.blocking_events], ["FOMC 2026-01-28 (high)"])

    def test_block_all_high(self):
        f = EventFilter(self.events, EventFilterConfig.block_all_high())
        c = f.check(TradeWindow(date(2026, 1, 5), date(2026, 1, 20)))
        self.assertTrue(c.blocked)

    def test_impact_threshold(self):
        w = TradeWindow(date(2026, 3, 10), date(2026, 3, 20))
        self.assertFalse(EventFilter(self.events).check(w).blocked)
        self.assertTrue(EventFilter(self.events, EventFilterConfig(min_impact="medium")).check(w).blocked)

    def test_buffers(self):
        w = TradeWindow(date(2026, 1, 29), date(2026, 2, 4))
        self.assertFalse(EventFilter(self.events).check(w).blocked)
        self.assertTrue(
            EventFilter(self.events, EventFilterConfig(buffer_before_days=1)).check(w).blocked
        )

    def test_earnings_only_for_its_ticker(self):
        f = EventFilter(self.events)
        self.assertTrue(f.check(TradeWindow(date(2026, 2, 9), date(2026, 2, 20), "XLF")).blocked)
        self.assertFalse(f.check(TradeWindow(date(2026, 2, 9), date(2026, 2, 20), "XLE")).blocked)
        self.assertFalse(f.check(TradeWindow(date(2026, 2, 9), date(2026, 2, 20))).blocked)

    def test_known_on_respected(self):
        late = [Event(date(2026, 1, 28), "FOMC", known_on=date(2026, 1, 20))]
        f = EventFilter(late)
        w = TradeWindow(date(2026, 1, 5), date(2026, 1, 30))
        self.assertFalse(f.check(w).blocked)
        self.assertTrue(f.check(w, known_as_of=date(2026, 1, 20)).blocked)

    def test_kept_and_rejected_split(self):
        res = EventFilter(self.events).filter([
            TradeWindow(date(2026, 1, 5), date(2026, 1, 20)),
            TradeWindow(date(2026, 1, 5), date(2026, 1, 30)),
        ])
        self.assertEqual((len(res.kept), res.removed), (0, 2))

    def test_latest_end_and_distances(self):
        f = EventFilter(self.events)
        end, nxt = f.latest_end_before_next_event(date(2026, 1, 5))
        # Strict default: the next major event is CPI on Jan 14.
        self.assertEqual((end, nxt.date), (date(2026, 1, 13), date(2026, 1, 14)))
        f = EventFilter(self.events, EventFilterConfig.fomc_earnings_only())
        end, nxt = f.latest_end_before_next_event(date(2026, 1, 5))
        self.assertEqual((end, nxt.date), (date(2026, 1, 27), date(2026, 1, 28)))
        end, nxt = f.latest_end_before_next_event(
            date(2026, 1, 5), None, [date(2026, 1, 16), date(2026, 1, 23), date(2026, 1, 30)]
        )
        self.assertEqual(end, date(2026, 1, 23))
        on_event, day_before, before_cpi = EventFilter(self.events).event_distances(
            [date(2026, 1, 28), date(2026, 1, 27), date(2026, 1, 13)]
        )
        self.assertEqual(on_event[1], 0)
        self.assertEqual(day_before[0], 1)
        self.assertEqual(before_cpi[0], 1)


class IntegrationTests(unittest.TestCase):
    def _run(self, *args):
        return subprocess.run(
            [sys.executable, str(ROOT / "scanner" / "run_scan.py"), *args],
            capture_output=True, text=True, cwd=ROOT,
        )

    def test_scanner_cli_csv(self):
        r = self._run("--event-filter", "csv:event_filter/data/us_macro_events.csv", "--top", "3")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("EVENT FILTER (csv:us_macro_events.csv)", r.stdout)
        self.assertIn("AVERAGE: 0 of 67; SPECIAL: 67 of 67", r.stdout)
        r2 = self._run("--event-filter", "csv:event_filter/data/us_macro_events.csv",
                      "--event-horizon", "entry", "--top", "3")
        self.assertIn("AVERAGE: 67 of 67; SPECIAL: 0 of 67", r2.stdout)
        r3 = self._run("--event-filter", "csv:event_filter/data/us_macro_events.csv",
                      "--event-policy", "fomc-earnings", "--top", "3")
        self.assertIn("SPECIAL: 42 of 67", r3.stdout)
        self.assertNotIn("SIMULATED EVENT CALENDAR", r.stdout)

    def test_scanner_cli_simulated_banner(self):
        r = self._run("--event-filter", "simulated", "--top", "3")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertGreaterEqual(r.stdout.count("SIMULATED EVENT CALENDAR"), 2)

    def test_scanner_cli_refuses_simulated_with_tos(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.csv"
            p.write_text("Underlying,TEST\n")
            r = self._run("--tos-csv", str(p), "--event-filter", "simulated")
        self.assertEqual(r.returncode, 2)
        self.assertIn("refusing --event-filter simulated", r.stderr)

    def test_scanner_default_unchanged_text(self):
        r = self._run("--top", "3")
        self.assertEqual(r.returncode, 0)
        self.assertNotIn("EVENT FILTER", r.stdout)
        self.assertIn("Candidates passing all filters: 67\n", r.stdout)

    def test_scanner_candidates_index_earnings_ignored(self):
        c = scan(SyntheticChainProvider())
        ev = [Event(date(2027, 1, 20), "EARNINGS", ticker="IWM")]
        kept, rejected = filter_candidates(c, date(2026, 12, 29), EventFilter(ev))
        self.assertEqual(len(rejected), 0)

    def test_pipeline_hook(self):
        idx = pd.bdate_range("2026-01-01", "2026-04-30")
        f = EventFilter([Event(date(2026, 1, 28), "FOMC")])
        kept, rejected = filter_candidate_days(idx, range(len(idx) - 15), f, horizon_trading_days=10)
        self.assertTrue(rejected)
        self.assertEqual(len(kept) + len(rejected), len(idx) - 15)
        cols = event_distance_columns(idx, f)
        self.assertEqual(cols.loc[pd.Timestamp("2026-01-28"), "days_since_event"], 0)
        with self.assertRaises(ValueError):
            filter_candidate_days(idx, [0], f)

    def test_impact_descriptive_rejects_simulated(self):
        close = load_close_csv(ROOT / "data" / "historical" / "spx_daily.csv")
        table = event_day_moves(close, bundled_macro_events().events())
        self.assertIn("FOMC", set(table["group"]))
        with self.assertRaises(ValueError):
            event_day_moves(close, SimulatedEventProvider().events())

    def test_example_runs(self):
        r = subprocess.run(
            [sys.executable, str(ROOT / "examples" / "event_filter_demo.py")],
            capture_output=True, text=True, cwd=ROOT,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("EVENT-DAY MOVES", r.stdout)


class RoutingTests(unittest.TestCase):
    events = FilterTests.events

    def test_classify_window_and_day(self):
        f = EventFilter(self.events)
        c = classify_window(f, TradeWindow(date(2026, 1, 5), date(2026, 1, 20)))
        self.assertEqual(c.day_class, SPECIAL)
        self.assertFalse(c.is_average)
        self.assertEqual(classify_day(f, date(2026, 1, 14)).day_class, SPECIAL)
        self.assertEqual(classify_day(f, date(2026, 1, 15)).day_class, AVERAGE)
        avg, special = route_windows(f, [
            TradeWindow(date(2026, 1, 15), date(2026, 1, 16)),
            TradeWindow(date(2026, 1, 5), date(2026, 1, 30)),
        ])
        self.assertEqual((len(avg), len(special)), (1, 1))

    def test_entry_horizon(self):
        w = TradeWindow(date(2026, 1, 5), date(2026, 2, 10))
        self.assertTrue(EventFilter(self.events).check(w).blocked)
        entry = EventFilter(self.events, EventFilterConfig(horizon="entry", entry_window_days=5))
        self.assertFalse(entry.check(w).blocked)

    def test_special_path_is_stub(self):
        path = UnimplementedSpecialDayPath()
        self.assertFalse(path.implemented)
        self.assertIsInstance(path, SpecialDayPath)
        with self.assertRaises(NotImplementedError):
            path.handle([])

    def test_average_only_excludes_special_analogues(self):
        idx = pd.bdate_range("2026-01-01", "2026-03-31")
        f = EventFilter([Event(date(2026, 1, 28), "FOMC")])
        kept, special = average_only(idx, range(len(idx)), f)
        self.assertEqual(len(special), 1)
        self.assertEqual(idx[special[0][0]], pd.Timestamp("2026-01-28"))
        self.assertNotIn(special[0][0], kept)
        kept_w, special_w = average_only(idx, range(len(idx) - 5), f, horizon_trading_days=5)
        self.assertGreater(len(special_w), 1)


if __name__ == "__main__":
    unittest.main()
