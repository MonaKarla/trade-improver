
"""Tests for per-module configuration files."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scanner import ScanConfig  # noqa: E402
from market_context.context import load_market_context_config  # noqa: E402
from trade_improver.analogues import load_analogues_config  # noqa: E402
from trade_improver.backtest import BacktestConfig, load_backtest_config  # noqa: E402
from trade_improver.condor_usecase import load_condor_config  # noqa: E402
from trade_improver.pricing import load_pricing_config  # noqa: E402
from trade_improver.synthetic import load_synthetic_config  # noqa: E402
from event_filter.similarity import EventSimilarityConfig  # noqa: E402


def normal(value):
    return json.loads(json.dumps(value))


LOADERS = {
    "scanner": lambda path=None: asdict(ScanConfig.from_config(path)),
    "market_context": load_market_context_config,
    "condor_usecase": load_condor_config,
    "backtest": load_backtest_config,
    "analogues": load_analogues_config,
    "synthetic": load_synthetic_config,
    "pricing": load_pricing_config,
    "event_similarity": lambda path=None: asdict(EventSimilarityConfig.from_config(path)),
}


class ConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, data, name="alternate.json"):
        p = self.dir / name
        p.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
        return p

    def run_python(self, code, env=None):
        e = {k: v for k, v in os.environ.items() if not k.startswith("TRADE_IMPROVER_CONFIG_")}
        e["PYTHONPATH"] = str(ROOT / "src")
        e.update(env or {})
        return subprocess.run(
            [sys.executable, "-c", code], cwd=self.dir, env=e, capture_output=True, text=True
        )

    def test_bundled_files_match_current_defaults(self):
        for name, load in LOADERS.items():
            with self.subTest(name=name):
                data = json.loads((ROOT / "config" / f"{name}.json").read_text())
                self.assertEqual(normal(load()), data)

    def test_partial_alternate_file_uses_code_defaults(self):
        p = self.write({})
        for name, load in LOADERS.items():
            with self.subTest(name=name):
                self.assertEqual(normal(load(p)), normal(load()))

    def test_alternate_files(self):
        p = self.write({"min_dte": 20, "universe": ["IWM"]})
        c = ScanConfig.from_config(p)
        self.assertEqual(c.min_dte, 20)
        self.assertEqual(c.universe, ("IWM",))
        self.assertEqual(ScanConfig().min_dte, 15)
        self.assertEqual(replace(c, max_dte=30).max_dte, 30)
        self.assertEqual(BacktestConfig.from_config(self.write({"limit_step": 0.2})).limit_step, 0.2)
        c = EventSimilarityConfig.from_config(self.write({"weights": {"phase": 3.0}}))
        self.assertEqual(c.weights["phase"], 3.0)
        self.assertEqual(c.weights["nearest_event_type"], 1.0)

    def test_invalid_settings(self):
        cases = [
            ("scanner", {"unknown": 1}),
            ("scanner", {"min_dte": 1.5}),
            ("scanner", {"min_dte": True}),
            ("scanner", {"min_dte": 50, "max_dte": 20}),
            ("scanner", {"min_prob_otm": 1.2}),
            ("scanner", {"universe": [1]}),
            ("scanner", {"wing_widths": []}),
            ("scanner", {"credit_basis": "other"}),
            ("scanner", '{"min_dte": 20, "min_dte": 21}'),
            ("scanner", '{"min_credit": NaN}'),
            ("scanner", "[]"),
            ("market_context", {"similarity_weights": {"ctx_fear_greed": 0}}),
            ("market_context", {"similarity_weights": {"unknown": 1}}),
            ("condor_usecase", {"strike_grid": 0}),
            ("condor_usecase", {"scan_min_vol": 0.5}),
            ("backtest", {"default_exit": 20}),
            ("backtest", {"cost_per_leg": -1}),
            ("analogues", {"k": 2, "min_neighbours": 3}),
            ("analogues", {"weights": {"typo": 1}}),
            ("synthetic", {"similarity_weights": {"vol_20d": -1}}),
            ("event_similarity", {"phase_scale_days": 0}),
        ]
        for name, data in cases:
            with self.subTest(name=name, data=data):
                with self.assertRaises(ValueError):
                    LOADERS[name](self.write(data))
        with self.assertRaises(FileNotFoundError):
            ScanConfig.from_config(self.dir / "missing.json")

    def test_environment_selects_active_defaults(self):
        shutil.copytree(ROOT / "config", self.dir / "all",
                        ignore=shutil.ignore_patterns("__pycache__"))
        folder = self.dir / "all"
        changes = {
            "scanner": {"min_dte": 21},
            "market_context": {"simulated_seed": 3, "similarity_weights": {"ctx_fear_greed": 0.5}},
            "condor_usecase": {"n_similar": 12, "wing_width": 40.0},
            "backtest": {"default_exit": 10, "limit_step": 0.2},
            "analogues": {"k": 6, "max_distance": 2.0, "weights": {"return_1d": 2.0}},
            "synthetic": {"seed": 11, "similarity_weights": {"vol_20d": 2.0}},
            "event_similarity": {"weights": {"phase": 3.0}},
        }
        for name, change in changes.items():
            (folder / f"{name}.json").write_text(json.dumps(change))
        code = """
import inspect
from trade_improver import analogues, backtest, condor_usecase, synthetic
from trade_improver.scanner import ScanConfig
from market_context.context import SimulatedMarketContextProvider, context_similarity_weights
from event_filter.similarity import EventSimilarityConfig
assert ScanConfig().min_dte == 21
assert SimulatedMarketContextProvider().seed == 3
assert SimulatedMarketContextProvider(seed=4).seed == 4
assert context_similarity_weights({})["ctx_fear_greed"] == 0.5
assert condor_usecase.WING_WIDTH == 40.0
assert inspect.signature(condor_usecase.run_usecase).parameters["n_similar"].default == 12
assert backtest.DEFAULT_EXIT == 10
assert backtest.BacktestConfig().limit_step == 0.2
m = analogues.AnalogueMatcher()
assert (m.k, m.max_distance, m.weights[0]) == (6, 2.0, 2.0)
assert synthetic.SEED == 11 and synthetic.SIMILARITY_WEIGHTS["vol_20d"] == 2.0
a = EventSimilarityConfig()
assert a.weights["phase"] == 3.0
a.weights["phase"] = 9.0
assert EventSimilarityConfig().weights["phase"] == 3.0
"""
        env = {"TRADE_IMPROVER_CONFIG_DIR": str(folder)}
        r = self.run_python(code, env)
        self.assertEqual(r.returncode, 0, r.stderr)

        other = self.write({"min_dte": 22})
        r = self.run_python(
            "from trade_improver.scanner import ScanConfig\nprint(ScanConfig().min_dte)",
            {**env, "TRADE_IMPROVER_CONFIG_SCANNER": str(other)},
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), "22")
        r = self.run_python(
            "import trade_improver.scanner",
            {"TRADE_IMPROVER_CONFIG_SCANNER": str(self.dir / "missing.json")},
        )
        self.assertNotEqual(r.returncode, 0)

    def test_scanner_cli(self):
        p = self.write({"min_dte": 35})
        cmd = [sys.executable, str(ROOT / "scanner" / "run_scan.py"),
               "--scanner-config", str(p), "--top", "0"]
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("DTE 35-40", r.stdout)
        self.write({"min_dte": "bad"})
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("min_dte", r.stderr)


if __name__ == "__main__":
    unittest.main()
