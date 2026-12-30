import subprocess
import sys
import unittest
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from event_filter import Event, EventFilter, bundled_macro_events  # noqa: E402
from event_filter.similarity import (  # noqa: E402
    EventSimilarityConfig,
    event_profile,
    event_similarity,
    rerank_by_event_similarity,
)

EVENTS = [
    Event(date(2026, 1, 9), "NFP"),
    Event(date(2026, 1, 14), "CPI"),
    Event(date(2026, 1, 28), "FOMC"),
    Event(date(2026, 2, 6), "NFP"),
    Event(date(2026, 2, 11), "CPI"),
    Event(date(2026, 1, 20), "SURVEY", impact="low"),
]


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.f = EventFilter(EVENTS)

    def test_profile_phase_and_type(self):
        p = event_profile(date(2026, 1, 16), EVENTS, self.f)
        self.assertTrue(p.is_average)
        self.assertEqual((p.nearest_type, p.phase, p.distance), ("CPI", "after", 2))
        p = event_profile(date(2026, 1, 27), EVENTS, self.f)
        self.assertEqual((p.nearest_type, p.phase, p.distance), ("FOMC", "before", 1))
        self.assertFalse(event_profile(date(2026, 1, 28), EVENTS, self.f).is_average)

    def test_minor_events_counted_in_window(self):
        p = event_profile(date(2026, 1, 16), EVENTS, self.f)
        self.assertEqual(p.minor_count, 1)

    def test_known_on_respected(self):
        late = EVENTS + [Event(date(2026, 1, 21), "FOMC", known_on=date(2026, 1, 19))]
        p = event_profile(date(2026, 1, 16), late, EventFilter(late))
        self.assertEqual(p.nearest_type, "CPI")  # the later-announced event is not known yet


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.f = EventFilter(EVENTS)

    def test_identical_setting_scores_one_and_bounds(self):
        a = event_profile(date(2026, 1, 16), EVENTS, self.f)
        score, b = event_similarity(a, a)
        self.assertAlmostEqual(score, 1.0)
        self.assertEqual(set(b), {"regime", "nearest_event_type", "phase", "impact", "minor_density"})
        other = event_profile(date(2026, 2, 3), EVENTS, self.f)
        s2, _ = event_similarity(a, other)
        self.assertTrue(0.0 <= s2 <= 1.0)
        self.assertLess(s2, 1.0)

    def test_special_day_gated_to_zero(self):
        a = event_profile(date(2026, 1, 16), EVENTS, self.f)
        special = event_profile(date(2026, 1, 28), EVENTS, self.f)
        score, b = event_similarity(a, special)
        self.assertEqual(score, 0.0)
        self.assertEqual(b["regime"], 0.0)

    def test_weights_configurable(self):
        a = event_profile(date(2026, 1, 16), EVENTS, self.f)
        c = event_profile(date(2026, 1, 27), EVENTS, self.f)
        s_default, _ = event_similarity(a, c)
        s_type, _ = event_similarity(a, c, EventSimilarityConfig(
            weights={"nearest_event_type": 1.0, "phase": 0.0 + 1e-9, "impact": 0.0 + 1e-9,
                     "minor_density": 1e-9}))
        self.assertNotAlmostEqual(s_default, s_type)


class RerankTests(unittest.TestCase):
    def test_rerank_drops_special_and_sorts(self):
        idx = pd.bdate_range("2026-01-02", "2026-02-27")
        f = EventFilter(EVENTS)
        today = list(idx).index(pd.Timestamp("2026-01-16"))
        ranked = rerank_by_event_similarity(idx, today, range(len(idx)), EVENTS, f)
        kept = {idx[i].date() for i, _, _ in ranked}
        for d in (date(2026, 1, 9), date(2026, 1, 14), date(2026, 1, 28), date(2026, 2, 6)):
            self.assertNotIn(d, kept)
        scores = [s for _, s, _ in ranked]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertAlmostEqual(ranked[0][1], 1.0)

    def test_special_today_returns_nothing(self):
        idx = pd.bdate_range("2026-01-02", "2026-02-27")
        today = list(idx).index(pd.Timestamp("2026-01-28"))
        self.assertEqual(
            rerank_by_event_similarity(idx, today, range(len(idx)), EVENTS, EventFilter(EVENTS)), []
        )

    def test_example_includes_similarity(self):
        r = subprocess.run(
            [sys.executable, str(ROOT / "examples" / "event_filter_demo.py")],
            capture_output=True, text=True, cwd=ROOT,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("EVENT SIMILARITY AMONG AVERAGE DAYS", r.stdout)
        self.assertTrue(bundled_macro_events().events())


if __name__ == "__main__":
    unittest.main()
