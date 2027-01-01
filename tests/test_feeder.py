"""Tests for the configurable option-chain and historical-data feeders."""

import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scanner.providers import (  # noqa: E402
    SyntheticChainProvider,
    SyntheticSymbol,
    TosCsvProvider,
    provider_from_config,
)
from trade_improver.data import load_ohlcv  # noqa: E402
from trade_improver.feeder import load_feeder_config, load_historical_ohlcv  # noqa: E402


@pytest.fixture
def write(tmp_path):
    def _write(data, name="feeder.json"):
        p = tmp_path / name
        p.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
        return p
    return _write


def csv_file(tmp_path, text=None, name="chain.csv"):
    p = tmp_path / name
    p.write_text(text or (
        "expiration,right,strike,bid,ask,delta,open_interest,volume\n"
        "2027-01-29,put,207,1.20,1.24,-0.20,5000,500\n"
    ), encoding="utf-8")
    return p


def cli(*args):
    return subprocess.run(
        [sys.executable, str(ROOT / "scanner/run_scan.py"), "--top", "0", *map(str, args)],
        cwd=ROOT, capture_output=True, text=True,
    )


def test_bundled_and_partial_config(write):
    bundled = json.loads((ROOT / "config/feeder.json").read_text())
    assert load_feeder_config() == bundled
    assert load_feeder_config(write({})) == bundled
    c = load_feeder_config(write({"synthetic": {"seed": 7}}))
    assert c["synthetic"]["seed"] == 7
    assert c["synthetic"]["symbols"] == bundled["synthetic"]["symbols"]
    assert load_feeder_config()["synthetic"]["seed"] == 20261229


@pytest.mark.parametrize("data", [
    {"mod": "synthetic"},
    {"mode": "broker"},
    {"synthetic": {"sed": 1}},
    {"synthetic": {"seed": -1}},
    {"synthetic": {"seed": True}},
    {"synthetic": {"seed": "1"}},
    {"synthetic": {"as_of": "2026-02-30"}},
    {"synthetic": {"symbols": []}},
    {"synthetic": {"symbols": [{"symbol": "IWM", "price": 100}]}},
    {"synthetic": {"symbols": [{"symbol": "IWM", "price": -1, "iv": .2, "liquidity": 1}]}},
    {"synthetic": {"symbols": [{"symbol": "IWM", "price": 1, "iv": .2, "liquidity": 1, "typo": 1}]}},
    {"synthetic": {"symbols": [
        {"symbol": "IWM", "price": 1, "iv": .2, "liquidity": 1},
        {"symbol": "IWM", "price": 1, "iv": .2, "liquidity": 1},
    ]}},
    {"synthetic": {"expiration_dtes": [0]}},
    {"synthetic": {"expiration_dtes": [1.5]}},
    {"synthetic": {"tick": 0}},
    {"synthetic": {"strike_min_ratio": 2}},
    {"synthetic": {"strike_bands": [
        {"below_price": 300, "step": 1}, {"below_price": 150, "step": 2},
    ]}},
    {"synthetic": {"volume_noise_min": 3}},
    {"tos_csv": {"underlying_price": -2}},
    {"tos_csv": {"underlying_price": "220"}},
    {"tos_csv": {"path": ""}},
    {"tos_csv": {"encoding": "no-such-encoding"}},
    {"tos_csv": {"delimiter": "xx"}},
    {"tos_csv": {"aliases": {"typo": ["x"]}}},
    {"tos_csv": {"date_formats": []}},
    {"historical": {"start_date": "2026-01-02", "end_date": "2026-01-01"}},
    {"historical": {"end_date": 5}},
    '{"mode": "synthetic", "mode": "tos_csv"}',
    '{"synthetic": {"tick": NaN}}',
])
def test_invalid_config(write, data):
    with pytest.raises(ValueError):
        load_feeder_config(write(data))


def test_missing_alternate_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_feeder_config(tmp_path / "missing.json")


def test_synthetic_alternate_config(write):
    p = write({"synthetic": {
        "seed": 3,
        "as_of": "2027-01-04",
        "symbols": [{"symbol": "ABC", "price": 100.0, "iv": 0.2, "liquidity": 1.0}],
        "expiration_dtes": [20],
        "strike_bands": [],
        "strike_step_above": 10.0,
        "strike_min_ratio": 0.9,
        "strike_max_ratio": 1.1,
    }})
    rows = provider_from_config(p).rows()
    assert {r.underlying for r in rows} == {"ABC"}
    assert {r.strike for r in rows} == {90.0, 100.0, 110.0, 120.0}
    assert {r.expiration for r in rows} == {date(2027, 1, 24)}
    assert len(rows) == 8
    direct = SyntheticChainProvider(
        seed=9, symbols=[SyntheticSymbol("XYZ", 100, .2, 1)], expiration_dtes=[10]
    )
    assert {r.underlying for r in direct.rows()} == {"XYZ"}
    assert {r.dte for r in direct.rows()} == {10}


def test_tos_configured_defaults_and_overrides(write, tmp_path):
    path = csv_file(tmp_path)
    p = write({"mode": "tos_csv", "tos_csv": {
        "path": str(path), "as_of": "2026-12-29",
        "underlying": "IWM", "underlying_price": 221.4, "default_iv": 0.3,
    }})
    provider = provider_from_config(p)
    row = provider.rows()[0]
    assert not provider.is_synthetic
    assert (row.underlying, row.underlying_price, row.dte, row.iv) == ("IWM", 221.4, 31, .3)
    override = provider_from_config(
        p, underlying="MDY", underlying_price=230.0, as_of=date(2027, 1, 1)
    ).rows()[0]
    assert (override.underlying, override.underlying_price, override.dte) == ("MDY", 230.0, 28)
    assert provider_from_config(p, mode="synthetic").is_synthetic
    with pytest.raises(ValueError):
        TosCsvProvider()


def test_tos_custom_csv_format(write, tmp_path):
    path = csv_file(tmp_path, (
        "underlying;underlying_price;expiration;kind;strike;bid;ask;delta;open_interest;volume\n"
        "IWM;221.4;2027/01/29;put;207;1.20;1.24;-0.20;none;500\n"
    ))
    c = load_feeder_config(write({"tos_csv": {
        "delimiter": ";",
        "date_formats": ["%Y/%m/%d"],
        "missing_values": ["none"],
        "aliases": {"right": ["kind"]},
    }}))
    rows = TosCsvProvider(path, as_of=date(2026, 12, 29), config=c).rows()
    assert len(rows) == 1
    assert rows[0].expiration == date(2027, 1, 29)
    assert rows[0].open_interest == 0


def test_historical_path_and_inclusive_dates(write):
    sample = ROOT / "data/sample/synthetic_ohlcv.csv"
    full = load_ohlcv(sample)
    start, end = full.index[2], full.index[5]
    c = load_feeder_config(write({"historical": {
        "path": "data/sample/synthetic_ohlcv.csv",
        "start_date": start.date().isoformat(),
        "end_date": end.date().isoformat(),
    }}))
    pd.testing.assert_frame_equal(load_historical_ohlcv(c), full.iloc[2:6])
    c["historical"]["start_date"] = None
    c["historical"]["end_date"] = None
    pd.testing.assert_frame_equal(load_historical_ohlcv(c), full)
    c["historical"]["start_date"] = "2100-01-01"
    with pytest.raises(ValueError, match="No historical data"):
        load_historical_ohlcv(c)


def test_environment_changes_defaults(write, tmp_path):
    path = csv_file(tmp_path)
    p = write({
        "synthetic": {"seed": 12, "expiration_dtes": [18]},
        "tos_csv": {"path": str(path), "underlying": "IWM", "underlying_price": 220.0},
        "historical": {"path": "data/sample/synthetic_ohlcv.csv"},
    })
    env = {k: v for k, v in os.environ.items() if not k.startswith("TRADE_IMPROVER_CONFIG_")}
    env.update({
        "TRADE_IMPROVER_CONFIG_FEEDER": str(p),
        "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "src")]),
    })
    code = """
from scanner import SyntheticChainProvider, TosCsvProvider
from trade_improver.feeder import historical_path
p = SyntheticChainProvider()
assert p.seed == 12 and p.expiration_dtes == (18,)
assert SyntheticChainProvider(seed=4).seed == 4
assert TosCsvProvider().rows()[0].underlying == "IWM"
assert historical_path().name == "synthetic_ohlcv.csv"
"""
    r = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_cli_modes(write, tmp_path):
    path = csv_file(tmp_path)
    p = write({"mode": "tos_csv", "tos_csv": {
        "path": str(path), "underlying": "IWM", "underlying_price": 221.4,
    }})
    real = cli("--feeder-config", p)
    assert real.returncode == 0, real.stderr
    assert "SYNTHETIC DATA" not in real.stdout
    synthetic = cli("--feeder-config", p, "--feeder", "synthetic")
    assert synthetic.returncode == 0, synthetic.stderr
    assert "SYNTHETIC DATA" in synthetic.stdout

    default = write({}, "default.json")
    explicit = cli("--feeder-config", default, "--tos-csv", path,
                   "--underlying", "IWM", "--price", "221.4")
    assert explicit.returncode == 0, explicit.stderr
    assert "SYNTHETIC DATA" not in explicit.stdout

    refused = cli("--feeder-config", p, "--context", "simulated")
    assert refused.returncode != 0
    assert "refusing" in refused.stderr
    refused_events = cli("--feeder-config", p, "--event-filter", "simulated")
    assert refused_events.returncode != 0
    assert "refusing" in refused_events.stderr

    missing = cli("--feeder", "tos_csv", "--feeder-config", default)
    assert missing.returncode != 0
    bad = cli("--feeder-config", write({"unknown": 1}, "bad.json"))
    assert bad.returncode != 0
    assert "unknown" in bad.stderr
