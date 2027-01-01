"""Load and align official Cboe daily volatility-index history."""

from __future__ import annotations

import io
import json
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from .feeder import resolve_path

CBOE_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{symbol}_History.csv"
YAHOO_URL = "https://query1.finance.yahoo.com/v8/finance/chart/%5E{symbol}?period1=0&period2=4102444800&interval=1d"

VOL_FEATURES = {
    "cboe_vix": ("VIX",),
    "vix3m_to_vix": ("VIX3M", "VIX"),
    "vix9d_to_vix": ("VIX9D", "VIX"),
    "cboe_skew": ("SKEW",),
    "vix_minus_realized_vol": ("VIX",),
    "cboe_vvix": ("VVIX",),
}
MISSING_MODES = ("forward_fill", "exclude")


def parse_volatility(text: str, symbol: str) -> pd.Series:
    frame = pd.read_csv(io.StringIO(text))
    frame.columns = [str(c).strip().upper() for c in frame.columns]
    value_col = "CLOSE" if "CLOSE" in frame.columns else symbol.upper()
    # Yahoo fallback files use DATE and CLOSE as well.
    if "DATE" not in frame.columns or value_col not in frame.columns:
        raise ValueError(f"{symbol}: expected Cboe columns DATE and CLOSE (or {symbol}).")
    raw = frame["DATE"].astype(str)
    iso = raw.str.match(r"^\d{4}-\d{2}-\d{2}$")
    if iso.all():
        dates = pd.to_datetime(raw, format="%Y-%m-%d", errors="raise")
    else:
        dates = pd.to_datetime(raw, format="%m/%d/%Y", errors="raise")
    if dates.isna().any() or dates.duplicated().any():
        raise ValueError(f"{symbol}: missing or duplicate dates.")
    values = pd.to_numeric(frame[value_col], errors="raise").astype(float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError(f"{symbol}: values must be finite and positive.")
    if len(frame) == 0:
        raise ValueError(f"{symbol}: empty volatility file.")
    s = pd.Series(values.to_numpy(), index=pd.DatetimeIndex(dates, name="date"), name=symbol)
    return s.sort_index()


def load_volatility(path: str | Path, symbol: str) -> pd.Series:
    return parse_volatility(Path(path).read_text(encoding="utf-8-sig"), symbol)


def align_volatility(index: pd.DatetimeIndex, series: pd.Series,
                     missing_data: str = "forward_fill", max_fill_calendar_days: int = 5
                     ) -> tuple[pd.Series, dict]:
    """Align to market dates using only observations on or before each date."""
    index = pd.DatetimeIndex(index)
    exact = series.reindex(index)
    if missing_data == "exclude":
        aligned = exact.copy()
    elif missing_data == "forward_fill":
        left = pd.DataFrame({"date": index.to_numpy()})
        right = pd.DataFrame({"observed": series.index.to_numpy(), "value": series.to_numpy()})
        left["date"] = pd.to_datetime(left["date"])
        right["observed"] = pd.to_datetime(right["observed"])
        merged = pd.merge_asof(
            left, right, left_on="date", right_on="observed", direction="backward",
            tolerance=pd.Timedelta(days=max_fill_calendar_days),
        )
        aligned = pd.Series(merged["value"].to_numpy(dtype=float), index=index)
    else:
        raise ValueError(f"missing_data must be one of {MISSING_MODES}")
    filled = index[exact.isna().to_numpy() & aligned.notna().to_numpy()]
    missing = index[aligned.isna().to_numpy()]
    info = {
        "source_start": series.index[0].date().isoformat(),
        "source_end": series.index[-1].date().isoformat(),
        "source_rows": int(len(series)),
        "market_days": int(len(index)),
        "same_day": int(exact.notna().sum()),
        "forward_filled_dates": [d.date().isoformat() for d in filled],
        "missing_days": int(len(missing)),
    }
    return aligned.astype(float), info


def add_volatility_features(features: pd.DataFrame, settings: dict):
    out = features.copy()
    weights = {k: float(v) for k, v in settings["weights"].items() if v > 0}
    symbols = []
    for feature in weights:
        for symbol in VOL_FEATURES[feature]:
            if symbol not in symbols:
                symbols.append(symbol)
    aligned = {}
    coverage = {}
    paths = {}
    for symbol in symbols:
        path = resolve_path(settings["paths"][symbol])
        series = load_volatility(path, symbol)
        aligned[symbol], info = align_volatility(
            pd.DatetimeIndex(features.index), series,
            settings["missing_data"], settings["max_fill_calendar_days"],
        )
        paths[symbol] = path
        manifest = path.parent / "volatility_sources.json"
        source = None
        if manifest.exists():
            source = json.loads(manifest.read_text(encoding="utf-8")).get(symbol)
        coverage[symbol] = {"path": str(settings["paths"][symbol]), "source": source, **info}

    for feature in weights:
        if feature == "cboe_vix":
            out[feature] = aligned["VIX"]
        elif feature == "vix3m_to_vix":
            out[feature] = aligned["VIX3M"] / aligned["VIX"]
        elif feature == "vix9d_to_vix":
            out[feature] = aligned["VIX9D"] / aligned["VIX"]
        elif feature == "cboe_skew":
            out[feature] = aligned["SKEW"]
        elif feature == "vix_minus_realized_vol":
            # Both values in annualized volatility percentage points.
            out[feature] = aligned["VIX"] - 100.0 * features["vol_20d"]
        elif feature == "cboe_vvix":
            out[feature] = aligned["VVIX"]
    return out, weights, paths, coverage


def _get(url: str) -> bytes:
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=30) as response:
        return response.read()


def _yahoo(symbol: str) -> tuple[bytes, str]:
    url = YAHOO_URL.format(symbol=symbol)
    payload = json.loads(_get(url))
    result = payload["chart"]["result"][0]
    closes = result["indicators"]["quote"][0]["close"]
    dates = pd.to_datetime(result["timestamp"], unit="s", utc=True).tz_convert(
        "America/New_York").strftime("%Y-%m-%d")
    frame = pd.DataFrame({"DATE": dates, "CLOSE": closes}).dropna()
    frame = frame.drop_duplicates("DATE", keep="last")
    return frame.to_csv(index=False, lineterminator="\n").encode(), url


def download_volatility(settings: dict) -> dict:
    """Download Cboe history; use Yahoo only if the Cboe download fails."""
    downloaded = {}
    manifests: dict[Path, dict] = {}
    for symbol, location in settings["paths"].items():
        url = CBOE_URL.format(symbol=symbol)
        try:
            content = _get(url)
            parse_volatility(content.decode("utf-8-sig"), symbol)
            source = {"provider": "Cboe", "url": url}
        except (OSError, ValueError) as exc:
            content, fallback = _yahoo(symbol)
            parse_volatility(content.decode("utf-8-sig"), symbol)
            source = {"provider": "Yahoo Finance", "url": fallback,
                      "cboe_error": str(exc)}
        source["retrieved"] = pd.Timestamp.now(tz="UTC").date().isoformat()
        downloaded[symbol] = (resolve_path(location), content, source)

    for symbol, (path, content, source) in downloaded.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        manifest = path.parent / "volatility_sources.json"
        if manifest not in manifests:
            manifests[manifest] = (
                json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
            )
        manifests[manifest][symbol] = source
    for manifest, data in manifests.items():
        manifest.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return {symbol: source for symbol, (_, _, source) in downloaded.items()}
