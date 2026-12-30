"""Run the SPX iron-condor use case on real historical SPX daily data.

Index levels and the similar-day search use real data. Option prices and P&L are
MODELED with toy Black-Scholes and are not real trading performance.

Usage (from the repository root):
    PYTHONPATH=src python examples/spx_condor_usecase.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trade_improver.condor_usecase import format_report, run_usecase
from trade_improver.data import load_ohlcv

DATA = ROOT / "data" / "historical" / "spx_daily.csv"
SOURCE_NOTE = (
    "S&P 500 index (^GSPC) daily OHLCV from Yahoo Finance chart API, "
    "data/historical/spx_daily.csv (Stooq CSV download was behind a browser check)"
)


def main() -> None:
    if not DATA.exists():
        raise SystemExit(f"Missing {DATA}. See README for the data source.")
    data = load_ohlcv(DATA)
    result = run_usecase(data, n_similar=50, years=5)
    print(format_report(data, result, SOURCE_NOTE))


if __name__ == "__main__":
    main()
