"""Tests for selectable, file-configured event-filter modes."""

import json
import os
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

from event_filter import (  # noqa: E402
    Event,
    EventFilter,
    EventFilterConfig,
    TradeWindow,
    classify_day,
    fallback_mode,
    filter_for_mode,
    get_mode,
    list_modes,
    load_modes,
    register_mode,
)
from event_filter import modes  # noqa: E402
from event_filter.compare import compare_modes  # noqa: E402
from event_filter.pipeline import (  # noqa: E402
    average_only,
    classify_days,
    event_distance_columns,
    filter_candidate_days,
)
from event_filter.similarity import event_profile, rerank_by_event_similarity  # noqa: E402


class ModeTests(unittest.TestCase):
    def setUp(self):
        self.saved = dict(modes._MODES)
        self.saved_fallback = modes._fallback
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        modes._MODES.clear()
        modes._MODES.update(self.saved)
        modes._fallback = self.saved_fallback
        self.tmp.cleanup()

    def write(self, data):
        p = Path(self.tmp.name) / "modes.json"
        p.write_text(json.dumps(data), encoding="utf-8")
        return p

    def test_presets_come_from_config(self):
        data = json.loads((ROOT / "config" / "event_filter.json").read_text())
        self.assertEqual([m.name for m in list_modes()], list(data["modes"]))
        self.assertEqual(fallback_mode(), "full_to_expiration")
        self.assertEqual(EventFilter([]).config, EventFilterConfig())
        self.assertEqual(get_mode("fomc_earnings").config, EventFilterConfig.fomc_earnings_only())

    def test_horizons(self):
        entry = date(2026, 1, 5)  # Monday
        window = TradeWindow(entry, entry + timedelta(days=35))
        cases = {
            # event date -> expected blocked status per mode
            date(2026, 1, 5): (True, True, True, True),
            date(2026, 1, 10): (False, True, True, True),
            date(2026, 1, 11): (False, False, True, True),
            date(2026, 1, 16): (False, False, True, True),
            date(2026, 1, 19): (False, False, False, True),
        }
        names = ("event_day", "entry_window", "holding_period", "full_to_expiration")
        for day, expected in cases.items():
            actual = tuple(
                EventFilter([Event(day, "CPI")], mode=n).check(window).blocked for n in names
            )
            self.assertEqual(actual, expected, day)

    def test_type_modes(self):
        entry = date(2026, 1, 5)
        window = TradeWindow(entry, entry + timedelta(days=35))
        events = [Event(date(2026, 1, 14), "CPI"), Event(date(2026, 1, 28), "FOMC")]
        self.assertTrue(filter_for_mode(events[:1], "full_to_expiration").check(window).blocked)
        self.assertFalse(filter_for_mode(events[:1], "fomc_only").check(window).blocked)
        self.assertTrue(filter_for_mode(events, "fomc_only").check(window).blocked)

    def test_register_and_errors(self):
        cfg = EventFilterConfig(horizon="day", buffer_before_days=1)
        register_mode("custom", cfg, "Custom day rule.")
        self.assertEqual(get_mode("custom").config, cfg)
        with self.assertRaises(ValueError):
            register_mode("custom", cfg, "Duplicate.")
        register_mode("custom", cfg, "Replacement.", overwrite=True)
        with self.assertRaises(ValueError):
            EventFilter([], mode="missing")
        with self.assertRaises(ValueError):
            EventFilter([], cfg, mode="event_day")

    def test_load_and_save_file(self):
        p = self.write({"modes": {"three_days": {
            "description": "Three calendar days after entry.",
            "based_on": "entry_window",
            "config": {"entry_window_days": 3},
        }}})
        load_modes(p)
        self.assertEqual(get_mode("three_days").config.horizon, "entry")
        self.assertEqual(get_mode("three_days").config.entry_window_days, 3)
        out = Path(self.tmp.name) / "saved.json"
        modes.save_modes(out)
        before = list_modes()
        load_modes(out, reset=True)
        self.assertEqual(list_modes(), before)

    def test_invalid_file_changes_nothing(self):
        bad_configs = [
            {"unknown": 1},
            {"entry_window_days": "3"},
            {"entry_window_days": True},
            {"entry_window_days": -1},
            {"horizon": "forever"},
            {"block_types": "FOMC"},
        ]
        before = list_modes()
        for bad in bad_configs:
            p = self.write({"modes": {
                "valid": {"description": "Valid.", "config": {}},
                "bad": {"description": "Bad.", "config": bad},
            }})
            with self.assertRaises(ValueError):
                load_modes(p)
            self.assertEqual(list_modes(), before)

    def run_cli(self, *args, env=None):
        e = dict(os.environ)
        if env:
            e.update(env)
        return subprocess.run(
            [sys.executable, *args], cwd=ROOT, env=e, capture_output=True, text=True
        )

    def test_alternate_config_environment(self):
        p = self.write({
            "fallback_mode": "only_day",
            "modes": {"only_day": {"description": "Day only.", "config": {"horizon": "day"}}},
        })
        env = {"TRADE_IMPROVER_CONFIG_EVENT_FILTER": str(p)}
        r = self.run_cli("scanner/run_scan.py", "--list-event-modes", env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("only_day (fallback)", r.stdout)
        self.assertNotIn("full_to_expiration", r.stdout)
        r = self.run_cli("scanner/run_scan.py", "--event-filter", "simulated", "--top", "0", env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("in entry day;", r.stdout)
        r = self.run_cli("-c", "from event_filter import EventFilter; print(EventFilter([]).config.horizon)", env=env)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "day")
        r = self.run_cli("scanner/run_scan.py", "--list-event-modes",
                         env={"TRADE_IMPROVER_CONFIG_EVENT_FILTER": str(p) + ".missing"})
        self.assertNotEqual(r.returncode, 0)

    def test_pipeline_and_similarity_share_mode(self):
        idx = pd.bdate_range("2026-01-02", "2026-02-27")
        events = [
            Event(date(2026, 1, 9), "NFP"),
            Event(date(2026, 1, 14), "CPI"),
            Event(date(2026, 1, 28), "FOMC"),
        ]
        base = EventFilter(events)
        days = list(range(len(idx)))
        for m in list_modes():
            named = EventFilter(events, mode=m.name)
            classified = [
                i for i, c in classify_days(idx, days, base, mode=m.name) if c.is_average
            ]
            kept, _ = filter_candidate_days(idx, days, base, mode=m.name)
            self.assertEqual(classified, kept, m.name)
            self.assertEqual(average_only(idx, days, named)[0], classified)
            profiles = []
            for i in days:
                p = event_profile(idx[i], events, base, mode=m.name)
                self.assertEqual(p.is_average, classify_day(named, idx[i].date()).is_average)
                if p.is_average:
                    profiles.append(i)
            self.assertEqual(profiles, classified, m.name)
            if classified:
                ranked = rerank_by_event_similarity(
                    idx, classified[0], days, events, base, mode=m.name
                )
                self.assertEqual(sorted(i for i, _, _ in ranked), classified, m.name)
        distances = event_distance_columns(idx, base, mode="fomc_only")
        expected = event_distance_columns(idx, EventFilter(events, mode="fomc_only"))
        pd.testing.assert_frame_equal(distances, expected)

    def test_legacy_similarity_gate(self):
        events = [Event(date(2026, 1, 14), "CPI")]
        day = date(2026, 1, 12)
        self.assertTrue(event_profile(day, events, EventFilter(events)).is_average)
        self.assertFalse(
            event_profile(day, events, EventFilter(events), mode="full_to_expiration").is_average
        )

    def test_compare(self):
        entry = date(2026, 1, 5)
        windows = [TradeWindow(entry, entry + timedelta(days=35))]
        events = [Event(date(2026, 1, 14), "CPI")]
        rows = compare_modes(windows, events, "event_day,full_to_expiration")
        self.assertEqual([(r.mode, r.special) for r in rows],
                         [("event_day", 0), ("full_to_expiration", 1)])
        self.assertEqual(len(compare_modes(windows, events)), len(list_modes()))
        self.assertEqual(compare_modes([], events)[0].special_share, 0.0)

    def test_scanner_cli(self):
        base = ["scanner/run_scan.py", "--event-filter",
                "csv:event_filter/data/us_macro_events.csv", "--top", "0"]
        r = self.run_cli(*base, "--event-mode", "entry_window",
                         "--compare-event-modes", "entry_window,fomc_only")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("mode entry_window:", r.stdout)
        self.assertIn("AVERAGE after event filter: 67", r.stdout)
        self.assertIn("EVENT MODE COMPARISON", r.stdout)
        p = self.write({"modes": {"extra": {
            "description": "Additional mode.", "config": {"horizon": "day"}}}})
        r = self.run_cli(*base, "--event-modes-file", str(p), "--event-mode", "extra")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("mode extra:", r.stdout)
        legacy = self.run_cli(*base, "--event-policy", "strict")
        named = self.run_cli(*base, "--event-mode", "full_to_expiration")
        self.assertEqual(legacy.returncode, 0, legacy.stderr)
        self.assertEqual(legacy.stdout, named.stdout.replace("mode full_to_expiration: ", ""))
        for extra in (
            ["--event-mode", "missing"],
            ["--event-mode", "event_day", "--event-policy", "strict"],
        ):
            self.assertNotEqual(self.run_cli(*base, *extra).returncode, 0)
        self.assertNotEqual(
            self.run_cli("scanner/run_scan.py", "--event-mode", "event_day").returncode, 0
        )


if __name__ == "__main__":
    unittest.main()
