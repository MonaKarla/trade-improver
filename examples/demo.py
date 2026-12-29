"""Run an offline, end-to-end demonstration on synthetic data."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd

from trade_improver.actions import Leg, Stage, Trade, enumerate_actions
from trade_improver.analogues import AnalogueMatcher
from trade_improver.backtest import run_walk_forward
from trade_improver.data import load_calendar, load_ohlcv
from trade_improver.pricing import mark, quote_order
from trade_improver.sentiment import daily_sentiment


def toy_base_model(history: pd.DataFrame) -> Trade:
    """Toy seed: buy a call after a rising five-day move, otherwise a put."""
    date = pd.Timestamp(history.index[-1])
    row = history.iloc[-1]
    rising = row["close"] >= history["close"].iloc[-6]
    strike = round(float(row["close"]) / 5.0) * 5.0
    legs = (Leg("call" if rising else "put", strike, 1),)
    expiration = date + pd.Timedelta(days=40)
    premium, _ = mark(legs, expiration, date, row)
    seed = quote_order(Trade(legs, expiration, 0.0), -premium)
    # Give the toy entry order a little room above the signal-day quote.
    return Trade(legs, expiration, round(seed.limit_price + 0.20, 4), side="debit")


def main() -> None:
    sample = ROOT / "data" / "sample"
    data = load_ohlcv(sample / "synthetic_ohlcv.csv")
    calendar = load_calendar(sample / "holidays.csv", sample / "events.csv")

    news = pd.DataFrame(
        {
            "timestamp": data.index + pd.Timedelta(hours=15),
            "text": ["Synthetic headline for the offline demo."] * len(data),
        }
    )
    data["sentiment"] = daily_sentiment(news).reindex(data.index, fill_value=0.0)

    result = run_walk_forward(data, toy_base_model, calendar, AnalogueMatcher(k=8))
    trades = result.trades

    print("SYNTHETIC DEMO ONLY - NOT A PERFORMANCE CLAIM")
    print("Prices and market features are artificial; options use toy model prices.")
    print("Grok sentiment is a stub and returned neutral sentiment (0.0).")
    print()
    print(f"Sample bars: {len(data)}")
    print(f"Entry action combinations: {len(enumerate_actions(Stage.ENTRY))}")
    print(f"Stored historical profiles: {len(result.store)}")
    for stage in Stage:
        count = sum(p.stage == stage for p in result.store.profiles)
        print(f"  {stage.value}: {count}")
    print(f"Stored state -> action -> outcome rows: {len(result.store.to_frame())}")
    print()
    print("Synthetic sample P&L (per share, net of toy transaction costs):")
    print(f"{'':18}{'filled entries':>16}{'sum of P&L':>14}")
    for label, key in (("Raw signal", "raw"), ("Analogue-adjusted", "adjusted")):
        filled = int(trades[f"{key}_filled"].sum())
        total = float(trades[f"{key}_pnl"].sum())
        print(f"{label:18}{filled:>10}/{len(trades):<5}{total:>14.4f}")
    print()
    print("Last five synthetic signals:")
    print(
        trades[
            ["date", "entry_action", "adjustment_action", "exit_action", "raw_pnl", "adjusted_pnl"]
        ]
        .tail(5)
        .assign(date=lambda f: f["date"].dt.strftime("%Y-%m-%d"))
        .to_string(index=False, float_format=lambda x: f"{x:.4f}")
    )
    print()
    print("SYNTHETIC DEMO ONLY. Validate on real historical data before drawing conclusions.")


if __name__ == "__main__":
    main()
