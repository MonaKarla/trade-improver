# SYNTHETIC, illustrative sample data with a DELIBERATELY EMBEDDED pattern.
# Synthetic prices, events, Greeks and greed index. A feasibility demonstration
# of the method only: NOT real market data and NOT a performance claim.
# Planted pattern: BETWEEN major events (4 trading days after the previous event),
# with neutral greed, wait_2d usually beats the unchanged signal; the edge is
# not planted near major events or at extreme greed/fear.
"""Run the condor use case on synthetic data in between-event and near-event states.

Usage (from the repository root):
    PYTHONPATH=src python examples/feasibility_demo.py
    PYTHONPATH=src python examples/feasibility_demo.py --regenerate
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from trade_improver.actions import UNCHANGED, Action
from trade_improver.condor_usecase import (
    format_report,
    prepare_features,
    run_usecase,
    scan_condor,
    simulate_entry_shift,
    with_iv_proxy,
)
from trade_improver.synthetic import (
    BANNER,
    BETWEEN_OFFSET,
    EVENT_INTERVAL,
    NEAR_OFFSET,
    PLANTED_PATTERN,
    SIMILARITY_WEIGHTS,
    load_feasibility_data,
    save_feasibility_data,
)

DATA = ROOT / "data" / "sample" / "feasibility_ohlcv.csv"
EVENTS = ROOT / "data" / "sample" / "feasibility_events.csv"
FIGURES = ROOT / "examples" / "figures"
WAIT_2D = Action(delay=2)


def state_text(features: pd.DataFrame, i: int) -> str:
    r = features.iloc[i]
    return chr(10).join(
        [
            f"   Trading days since previous major event: {r.days_since_event:g}; "
            f"to next major event: {r.days_to_next_event:g}",
            f"   Short-leg Greeks: delta {r.delta:.3f}, gamma {r.gamma:.5f}, "
            f"theta {r.theta:.3f}, vega {r.vega:.3f}",
            f"   Greed index: {r.greed_index:.1f} / 100 (used only to find comparable days)",
        ]
    )


def run(data: pd.DataFrame, calendar):
    return run_usecase(
        data,
        n_similar=50,
        years=5,
        calendar=calendar,
        similarity_weights=SIMILARITY_WEIGHTS,
    )


def historical_outcomes(data: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Descriptive five-year outcomes; these rows are not an additional matching input."""
    priced = with_iv_proxy(data, features)
    today = len(data) - 1
    start = pd.Timestamp(data.index[today]) - pd.DateOffset(years=5)
    rows = []
    for i in range(50, today - 12):
        if data.index[i] < start:
            continue
        signal = scan_condor(priced, features, i)
        if signal is None:
            continue
        offset = int(features["days_since_event"].iloc[i])
        rows.append(
            {
                "date": pd.Timestamp(data.index[i]),
                "offset": offset,
                "near": offset <= 1 or offset >= EVENT_INTERVAL - 2,
                "greed_index": float(features["greed_index"].iloc[i]),
                "unchanged": simulate_entry_shift(priced, signal, UNCHANGED)[0],
                "wait_2d": simulate_entry_shift(priced, signal, WAIT_2D)[0],
            }
        )
    return pd.DataFrame(rows)


def print_history(data: pd.DataFrame, features: pd.DataFrame, history: pd.DataFrame) -> None:
    print("HISTORICAL REGIME SUMMARY (SYNTHETIC; descriptive five-year comparison)")
    returns = np.log(data["close"]).diff()
    recent = data.index >= pd.Timestamp(data.index[-1]) - pd.DateOffset(years=5)
    since = features["days_since_event"].to_numpy()
    near = (since <= 1) | (since >= EVENT_INTERVAL - 2)
    print(
        "   Annualized volatility of daily returns: "
        f"near-event days {returns[recent & near].std() * np.sqrt(252):.1%}; "
        f"between-event days {returns[recent & ~near].std() * np.sqrt(252):.1%}"
    )
    target = history["offset"] == BETWEEN_OFFSET
    neutral = history["greed_index"].between(35, 65)
    groups = [
        ("Between, neutral greed", target & neutral),
        ("Between, extreme greed/fear", target & ~neutral),
        ("One day before event", history["offset"] == NEAR_OFFSET),
    ]
    print(f"   {'group':<29} {'signals':>7} {'unchanged':>11} {'wait_2d':>10} {'wait_2d better':>16}")
    for name, mask in groups:
        g = history[mask]
        if g.empty:
            continue
        beat = np.mean(g["wait_2d"] > g["unchanged"] + 1e-12)
        print(
            f"   {name:<29} {len(g):>7} {g['unchanged'].mean():>+11.2f} "
            f"{g['wait_2d'].mean():>+10.2f} {beat:>16.0%}"
        )
    print("   P&L columns are mean modeled P&L per share; between-event rows use day 4 after an event.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regenerate", action="store_true", help="Regenerate the fixed-seed synthetic CSVs.")
    args = parser.parse_args()
    if args.regenerate or not DATA.exists() or not EVENTS.exists():
        save_feasibility_data(DATA, EVENTS)

    data, calendar = load_feasibility_data(DATA, EVENTS)
    features = prepare_features(data, calendar=calendar)
    between = run(data, calendar)

    near_i = next(
        i for i in range(len(data) - 1, -1, -1)
        if int(features["days_since_event"].iloc[i]) == NEAR_OFFSET and 35 <= features["greed_index"].iloc[i] <= 65
    )
    near = run(data.iloc[: near_i + 1], calendar)
    history = historical_outcomes(data, features)

    print(BANNER)
    print(PLANTED_PATTERN)
    print(
        f"Synthetic schedule: CPI, FOMC and earnings report in rotation, every "
        f"{EVENT_INTERVAL} trading days. Fit the trade between the major events."
    )
    print(
        "Greeks: signed sum for the short call and short put of each day's proposed "
        "35-day iron condor (toy Black-Scholes)."
    )
    print()
    print("=== A. BETWEEN MAJOR EVENTS ===")
    print(state_text(features, len(data) - 1))
    print()
    print(
        format_report(
            data,
            between,
            "data/sample/feasibility_ohlcv.csv; events: data/sample/feasibility_events.csv",
            synthetic=True,
            similarity_weights=SIMILARITY_WEIGHTS,
        )
    )

    print()
    print("=== B. NEAR A MAJOR EVENT (same pipeline, earlier as-of date) ===")
    print(f"   As-of date: {data.index[near_i]:%Y-%m-%d}")
    print(state_text(features, near_i))
    t = near.table.set_index("action")
    print(f"   Selected similar days: {len(near.similar)}; scanned signals: {len(near.signals)}")
    print(
        f"   wait_2d beat unchanged: {t.loc['wait_2d', 'beat_unchanged']:.0%}; "
        f"mean modeled P&L: wait_2d {t.loc['wait_2d', 'mean_pnl']:+.2f}, "
        f"unchanged {t.loc['unchanged', 'mean_pnl']:+.2f}"
    )
    print(f"   Pipeline decision: {near.decision.name if near.decision is not None else 'none'}")
    print()
    print("   Retrieved days by trading days since previous event (offset: count)")
    for label, result in (("A between", between), ("B near   ", near)):
        counts = (
            features["days_since_event"]
            .iloc[[i for i, _ in result.similar]]
            .astype(int)
            .value_counts()
            .sort_index()
        )
        print(f"   {label}: " + ", ".join(f"{k}: {v}" for k, v in counts.items()))

    print()
    print_history(data, features, history)
    try:
        from trade_improver.feasibility_charts import save_charts
    except ModuleNotFoundError as exc:
        if exc.name != "matplotlib":
            raise
        raise SystemExit("Chart output requires matplotlib: python -m pip install matplotlib") from exc

    paths = save_charts(FIGURES, data, features, calendar, between, near, history, EVENT_INTERVAL)
    print()
    print("CHARTS")
    for path in paths:
        print(f"   {path}")
    print()
    print(BANNER)


if __name__ == "__main__":
    main()
