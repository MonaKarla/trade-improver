"""Tests for selectable event sources (none / simulated / real) and VIX."""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from trade_improver.condor_usecase import prepare_features, run_usecase  # noqa: E402
from trade_improver.data import load_ohlcv  # noqa: E402
from trade_improver.event_sources import (  # noqa: E402
    load_event_source,
    load_event_sources_config,
    load_vix,
    similarity_setup,
    vix_feature,
)
from trade_improver.walk_forward import assert_no_look_ahead, run_walk_forward_eval  # noqa: E402

SPX = ROOT / "data" / "historical" / "spx_daily.csv"
EVENTS = ROOT / "data" / "events" / "fomc_cpi_2021_2027.csv"


class EventFileTests(unittest.TestCase):
    def test_real_file_is_real_and_sourced(self):
        with EVENTS.open() as fh:
            rows = list(csv.DictReader(fh))
        self.assertTrue(rows)
        self.assertEqual({r["type"] for r in rows}, {"FOMC", "CPI"})
        self.assertTrue(all(r["is_simulated"] == "false" for r in rows))
        for r in rows:
            if r["type"] == "FOMC":
                self.assertIn("federalreserve.gov", r["source"])
            else:
                self.assertIn("bls.gov", r["source"])
        dates = [r["date"] for r in rows]
        self.assertEqual(dates, sorted(dates))
        # Spot checks against the official calendars.
        fomc = {r["date"] for r in rows if r["type"] == "FOMC"}
        cpi = {r["date"] for r in rows if r["type"] == "CPI"}
        self.assertIn("2024-09-18", fomc)
        self.assertIn("2022-06-15", fomc)
        self.assertNotIn("2025-08-22", fomc)  # notation vote, not a meeting
        self.assertIn("2025-10-24", cpi)  # delayed September 2025 CPI
        self.assertIn("2025-12-18", cpi)
        self.assertFalse(any(d.startswith("2025-11") for d in cpi))  # October 2025 CPI not published


class EventSourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_ohlcv(SPX)

    def test_modes(self):
        none = load_event_source("none")
        self.assertIsNone(none.calendar)
        sim = load_event_source("simulated", start=self.data.index[0], end=self.data.index[-1])
        real = load_event_source("real")
        self.assertTrue(sim.is_simulated)
        self.assertFalse(real.is_simulated)
        self.assertEqual(real.count, 127)
        self.assertNotEqual({e.date for e in sim.calendar.events},
                            {e.date for e in real.calendar.events})
        with self.assertRaises(ValueError):
            load_event_source("official")

    def test_event_features_defined_at_sample_end(self):
        for name in ("simulated", "real"):
            src = load_event_source(name, start=self.data.index[0], end=self.data.index[-1])
            f = prepare_features(self.data, calendar=src.calendar)
            self.assertTrue(np.isfinite(f["days_to_next_event"].iloc[-1]), name)
            self.assertTrue(np.isfinite(f["days_since_event"].iloc[-1]), name)

    def test_none_keeps_price_only_result(self):
        kwargs, _, _, _ = similarity_setup(self.data, "none", "none")
        self.assertEqual(kwargs, {})
        base = run_usecase(self.data)
        self.assertEqual(base.decision.name, "strike_up")

    def test_real_events_change_matching_without_lookahead_columns(self):
        kwargs, cal, _, notes = similarity_setup(self.data, "real", "none")
        self.assertIn("calendar", kwargs)
        res = run_usecase(self.data, **kwargs)
        self.assertEqual(len(res.signals), 50)
        self.assertTrue(any("real FOMC/CPI" in n for n in notes))

    def test_vix_is_real_and_aligned(self):
        vix = load_vix()
        self.assertGreater(len(vix), 5000)
        feat = vix_feature(pd.DatetimeIndex(self.data.index), vix)
        self.assertTrue(np.isfinite(feat["vix_close"]).all())
        common = vix.index.intersection(self.data.index)
        self.assertAlmostEqual(float(feat.loc[common[-1], "vix_close"]), float(vix.loc[common[-1]]))

    def test_walk_forward_with_real_events_has_no_look_ahead(self):
        kwargs, cal, extra, _ = similarity_setup(self.data, "real", "fred")
        res = run_walk_forward_eval(
            self.data, train_days=504, test_days=126, calendar=cal,
            similarity_weights=kwargs["similarity_weights"], extra_features=extra,
        )
        assert_no_look_ahead(res)
        self.assertGreater(res.summary["test_signals"], 100)

    def test_config_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "es.json"
            p.write_text(json.dumps({"event_source": "real", "vix_source": "fred"}))
            cfg = load_event_sources_config(p)
            self.assertEqual(cfg["event_source"], "real")
            p.write_text(json.dumps({"event_source": "made_up"}))
            with self.assertRaises(ValueError):
                load_event_sources_config(p)


if __name__ == "__main__":
    unittest.main()
