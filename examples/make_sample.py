"""Regenerate the deterministic synthetic sample data. Does not use real markets."""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "sample"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    holiday = pd.Timestamp("2024-02-19")
    dates = pd.bdate_range("2024-01-02", periods=120)
    dates = dates[dates != holiday]
    rows = []
    previous = 100.0
    for date in dates:
        opening = previous * (1.0 + rng.normal(0, 0.002))
        closing = opening * (1.0 + rng.normal(0, 0.008))
        high = max(opening, closing) * (1.0 + abs(rng.normal(0, 0.003)))
        low = min(opening, closing) * (1.0 - abs(rng.normal(0, 0.003)))
        rows.append(
            {
                "date": date.strftime("%Y-%m-%d"),
                "open": round(opening, 4),
                "high": round(high + 0.0001, 4),
                "low": round(low - 0.0001, 4),
                "close": round(closing, 4),
                "volume": int(rng.integers(100_000, 200_000)),
                "tick_imbalance": round(float(rng.uniform(-1, 1)), 4),
                "implied_volatility": round(float(rng.uniform(0.18, 0.25)), 4),
            }
        )
        previous = rows[-1]["close"]
    pd.DataFrame(rows).to_csv(OUT / "synthetic_ohlcv.csv", index=False)
    pd.DataFrame({"date": [holiday.strftime("%Y-%m-%d")]}).to_csv(
        OUT / "holidays.csv", index=False
    )
    pd.DataFrame(
        {
            "date": ["2024-01-31", "2024-03-20", "2024-05-01"],
            "known_on": ["2024-01-01"] * 3,
            "name": ["Synthetic scheduled event"] * 3,
        }
    ).to_csv(OUT / "events.csv", index=False)


if __name__ == "__main__":
    main()
