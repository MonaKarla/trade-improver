"""Shared, validated settings for the option-chain and historical-data feeders."""

from __future__ import annotations

import codecs
import copy
import math
from datetime import date
from pathlib import Path

from config.loader import load_settings, require

ROOT = Path(__file__).resolve().parents[2]
FEEDER_MODES = ("synthetic", "tos_csv")

DEFAULTS = {
    "mode": "synthetic",
    "synthetic": {
        "seed": 20261229,
        "as_of": "2026-12-29",
        "symbols": [
            {"symbol": "IWM", "price": 221.40, "iv": 0.22, "liquidity": 1.0},
            {"symbol": "IJR", "price": 112.75, "iv": 0.21, "liquidity": 0.8},
            {"symbol": "MDY", "price": 236.10, "iv": 0.19, "liquidity": 0.6},
            {"symbol": "XLF", "price": 52.30, "iv": 0.18, "liquidity": 0.7},
            {"symbol": "EEM", "price": 91.20, "iv": 0.20, "liquidity": 0.5},
            {"symbol": "TLT", "price": 88.60, "iv": 0.15, "liquidity": 0.7},
            {"symbol": "XLE", "price": 268.90, "iv": 0.24, "liquidity": 0.5},
        ],
        "expiration_dtes": [9, 17, 24, 31, 38, 52],
        "strike_bands": [
            {"below_price": 150.0, "step": 1.0},
            {"below_price": 300.0, "step": 2.5},
        ],
        "strike_step_above": 5.0,
        "strike_min_ratio": 0.75,
        "strike_max_ratio": 1.25,
        "days_per_year": 365.0,
        "put_skew": 0.25,
        "call_skew": 0.10,
        "liquidity_width": 0.08,
        "tenor_decay_days": 60.0,
        "base_open_interest": 20000.0,
        "open_interest_noise_min": 0.4,
        "open_interest_noise_max": 1.6,
        "open_interest_extra_max": 40,
        "volume_ratio": 0.15,
        "volume_noise_min": 0.2,
        "volume_noise_max": 1.8,
        "tick": 0.01,
        "spread_liquidity_factor": 3.0,
        "min_liquidity": 0.1,
        "low_value_threshold": 3.0,
        "low_value_spread": 0.01,
        "high_value_threshold": 8.0,
        "high_value_spread": 0.02,
        "min_mid": 0.01,
    },
    "tos_csv": {
        "path": None,
        "as_of": None,
        "underlying": None,
        "underlying_price": None,
        "encoding": "utf-8-sig",
        "delimiter": ",",
        "default_iv": 0.0,
        "grid_header_rows": 15,
        "date_formats": ["%Y-%m-%d", "%m/%d/%Y", "%m/%d/%y", "%d %b %y", "%d %b %Y"],
        "missing_values": ["", "-", "--", "N/A", "n/a"],
        "aliases": {
            "openinterest": ["openinterest", "openint", "oi"],
            "volume": ["volume", "vol"],
            "iv": ["iv", "implvol", "impliedvolatility"],
            "right": ["right", "type", "putcall"],
            "underlyingprice": ["underlyingprice", "underlyinglast", "spot"],
        },
    },
    "historical": {
        "symbol": "^GSPC",
        "path": "data/historical/spx_daily.csv",
        "source": (
            "S&P 500 index (^GSPC) daily OHLCV from Yahoo Finance chart API, "
            "data/historical/spx_daily.csv (Stooq CSV download was behind a browser check)"
        ),
        "start_date": None,
        "end_date": None,
    },
}

NULLABLE = {
    "tos_csv.path": "",
    "tos_csv.as_of": "",
    "tos_csv.underlying": "",
    "tos_csv.underlying_price": 0.0,
    "historical.start_date": "",
    "historical.end_date": "",
}


def resolve_path(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def _date(value, name):
    require(isinstance(value, str), f"{name} must be an ISO date YYYY-MM-DD")
    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        raise ValueError(f"{name} must be an ISO date YYYY-MM-DD, got {value!r}") from None
    require(parsed.isoformat() == value, f"{name} must be an ISO date YYYY-MM-DD, got {value!r}")
    return parsed


def _validate_items(name, items, fields):
    for i, item in enumerate(items):
        where = f"{name}[{i}]"
        unknown = sorted(set(item) - set(fields))
        missing = sorted(set(fields) - set(item))
        require(not unknown, f"{where}: unknown setting(s): {', '.join(unknown)}")
        require(not missing, f"{where}: missing setting(s): {', '.join(missing)}")
        for key, kind in fields.items():
            value = item[key]
            if kind is str:
                require(isinstance(value, str) and bool(value.strip()),
                        f"{where}.{key} must be a non-empty string")
            else:
                require(isinstance(value, (int, float)) and not isinstance(value, bool)
                        and math.isfinite(value) and value > 0,
                        f"{where}.{key} must be a finite positive number")


def validate_feeder_config(c):
    require(c["mode"] in FEEDER_MODES, f"mode must be one of {FEEDER_MODES}")
    s = c["synthetic"]
    require(s["seed"] >= 0, "synthetic.seed must be >= 0")
    _date(s["as_of"], "synthetic.as_of")
    _validate_items("synthetic.symbols", s["symbols"],
                    {"symbol": str, "price": float, "iv": float, "liquidity": float})
    names = [x["symbol"] for x in s["symbols"]]
    require(len(names) == len(set(names)), "synthetic.symbols must not contain duplicate symbols")
    require(bool(s["symbols"]), "synthetic.symbols must not be empty")
    require(bool(s["expiration_dtes"]) and all(d > 0 for d in s["expiration_dtes"]),
            "synthetic.expiration_dtes must contain positive integers")
    require(len(set(s["expiration_dtes"])) == len(s["expiration_dtes"]),
            "synthetic.expiration_dtes must not contain duplicates")
    _validate_items("synthetic.strike_bands", s["strike_bands"],
                    {"below_price": float, "step": float})
    limits = [b["below_price"] for b in s["strike_bands"]]
    require(all(a < b for a, b in zip(limits, limits[1:])),
            "synthetic.strike_bands must be ordered by ascending below_price")
    for key in ("strike_step_above", "days_per_year", "liquidity_width",
                "tenor_decay_days", "tick", "min_liquidity", "min_mid"):
        require(s[key] > 0, f"synthetic.{key} must be positive")
    for key, value in s.items():
        if isinstance(value, (int, float)) and key != "seed":
            require(value >= 0, f"synthetic.{key} must be >= 0")
    require(0 < s["strike_min_ratio"] < s["strike_max_ratio"],
            "synthetic strike ratios must satisfy 0 < minimum < maximum")
    require(s["open_interest_extra_max"] >= 1, "synthetic.open_interest_extra_max must be >= 1")
    require(s["open_interest_noise_min"] <= s["open_interest_noise_max"],
            "synthetic.open_interest_noise_min must be <= open_interest_noise_max")
    require(s["volume_noise_min"] <= s["volume_noise_max"],
            "synthetic.volume_noise_min must be <= volume_noise_max")
    require(s["low_value_threshold"] <= s["high_value_threshold"],
            "synthetic.low_value_threshold must be <= high_value_threshold")

    t = c["tos_csv"]
    for key in ("path", "underlying"):
        require(t[key] is None or bool(t[key].strip()), f"tos_csv.{key} must be null or non-empty")
    if t["as_of"] is not None:
        _date(t["as_of"], "tos_csv.as_of")
    require(t["underlying_price"] is None or t["underlying_price"] > 0,
            "tos_csv.underlying_price must be null or positive")
    require(t["default_iv"] >= 0, "tos_csv.default_iv must be >= 0")
    require(t["grid_header_rows"] >= 1, "tos_csv.grid_header_rows must be >= 1")
    try:
        codecs.lookup(t["encoding"])
        "".encode(t["encoding"])
    except (LookupError, TypeError):
        raise ValueError(f"tos_csv.encoding: unknown text encoding {t['encoding']!r}") from None
    require(len(t["delimiter"]) == 1 and t["delimiter"] not in '\r\n"',
            "tos_csv.delimiter must be a single character other than a quote or newline")
    require(bool(t["date_formats"]) and all(f.strip() for f in t["date_formats"]),
            "tos_csv.date_formats must contain non-empty formats")
    for key, values in t["aliases"].items():
        require(bool(values), f"tos_csv.aliases.{key} must not be empty")
        require(all(v and v.isascii() and v.isalpha() and v.islower() for v in values),
                f"tos_csv.aliases.{key} must contain normalized lowercase letters only")

    h = c["historical"]
    for key in ("symbol", "path", "source"):
        require(bool(h[key].strip()), f"historical.{key} must not be empty")
    start = _date(h["start_date"], "historical.start_date") if h["start_date"] is not None else None
    end = _date(h["end_date"], "historical.end_date") if h["end_date"] is not None else None
    require(start is None or end is None or start <= end,
            "historical.start_date must be <= historical.end_date")


def load_feeder_config(path=None) -> dict:
    return load_settings("feeder", copy.deepcopy(DEFAULTS), path,
                         nullable=NULLABLE, validate=validate_feeder_config)


def historical_path(config: dict | None = None) -> Path:
    c = get_feeder_config() if config is None else config
    return resolve_path(c["historical"]["path"])


def filter_historical_dates(data, config: dict | None = None):
    """Restrict historical data to the inclusive configured date range."""
    h = (get_feeder_config() if config is None else config)["historical"]
    import pandas as pd

    mask = pd.Series(True, index=data.index)
    if h["start_date"] is not None:
        mask &= data.index >= pd.Timestamp(h["start_date"])
    if h["end_date"] is not None:
        mask &= data.index <= pd.Timestamp(h["end_date"])
    if h["start_date"] is None and h["end_date"] is None:
        return data
    out = data.loc[mask.to_numpy()]
    if out.empty:
        raise ValueError("No historical data in the configured date range.")
    return out


def load_historical_ohlcv(config: dict | None = None):
    from .data import load_ohlcv

    return filter_historical_dates(load_ohlcv(historical_path(config)), config)


def get_feeder_config() -> dict:
    global _ACTIVE
    if _ACTIVE is None:
        _ACTIVE = load_feeder_config()
    return _ACTIVE


_ACTIVE = None
