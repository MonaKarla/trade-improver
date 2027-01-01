"""Show the event_filter module: AVERAGE / SPECIAL routing for scanner
candidates and Trade Improver candidate days, plus descriptive event-day moves.

Uses the bundled official FOMC / CPI / Employment Situation dates and, for
comparison, the seeded SIMULATED calendar. Option chains are SYNTHETIC.

Usage (from the repository root):
    python examples/event_filter_demo.py
    python examples/event_filter_demo.py --modes
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from event_filter import (  # noqa: E402
    EventFilter,
    EventFilterConfig,
    SimulatedEventProvider,
    UnimplementedSpecialDayPath,
    bundled_macro_events,
    candidate_window,
    filter_candidates,
)
from event_filter.impact import event_day_moves, load_close_csv  # noqa: E402
from event_filter.pipeline import average_only  # noqa: E402
from scanner import SyntheticChainProvider, scan  # noqa: E402
from trade_improver.synthetic import load_feasibility_data  # noqa: E402

STRICT = EventFilterConfig()
LOOSE = EventFilterConfig.fomc_earnings_only()
ENTRY5 = replace(STRICT, horizon="entry", entry_window_days=5)


def scanner_part() -> None:
    chains = SyntheticChainProvider()
    as_of = chains.as_of
    candidates = scan(chains)
    print(f"=== 1. SCANNER CANDIDATES (SYNTHETIC chains, scan date {as_of}) ===")
    settings = (
        ("strict, full window to expiration", STRICT),
        ("strict, entry neighborhood 5 days", ENTRY5),
        ("FOMC/earnings only, full window", LOOSE),
    )
    for cal_name, events in (("official dates", bundled_macro_events().events()),
                             ("SIMULATED dates", SimulatedEventProvider().events())):
        for name, cfg in settings:
            kept, special = filter_candidates(candidates, as_of, EventFilter(events, cfg))
            print(
                f"   {cal_name:<16} {name:<36} SPECIAL {len(special):>3} of "
                f"{len(candidates)}; AVERAGE {len(kept):>3}"
            )
    _, special = filter_candidates(candidates, as_of, EventFilter(bundled_macro_events().events()))
    if special:
        c, chk = special[0]
        print("   Example SPECIAL: " + candidate_window(c, as_of).label + " because of "
              + "; ".join(e.label() for e in chk.blocking_events))
    print("   SPECIAL candidates are excluded from this pipeline and routed to the")
    print(f"   special-day path (implemented: {UnimplementedSpecialDayPath.implemented}; future work).")


def pipeline_part() -> None:
    data, _ = load_feasibility_data(
        ROOT / "data" / "sample" / "feasibility_ohlcv.csv",
        ROOT / "data" / "sample" / "feasibility_events.csv",
    )
    idx = pd.DatetimeIndex(data.index)
    today = len(idx) - 1
    cands = [
        i for i in range(today)
        if idx[i] >= idx[today] - pd.DateOffset(years=5) and i + 12 < today + 1
    ]
    events = bundled_macro_events().events()
    print(f"=== 2. TRADE IMPROVER HISTORICAL DAYS (as of {idx[today]:%Y-%m-%d}, official dates) ===")
    rows = (
        ("strict, the day itself", STRICT, {}),
        ("strict, entry neighborhood 5 days", ENTRY5, {"horizon_calendar_days": 35}),
        ("strict, window to final exit (12 trading days)", STRICT, {"horizon_trading_days": 12}),
        ("strict, window to expiration (35 calendar days)", STRICT, {"horizon_calendar_days": 35}),
        ("FOMC/earnings only, window to expiration", LOOSE, {"horizon_calendar_days": 35}),
    )
    for name, cfg, kw in rows:
        kept, special = average_only(idx, cands, EventFilter(events, cfg), **kw)
        print(f"   {name:<48} SPECIAL {len(special):>4} of {len(cands)}; AVERAGE {len(kept):>4}")
    print("   Only AVERAGE days would stay in the analogue pool. Opt-in; demos unchanged.")


def impact_part() -> None:
    print("=== 3. DESCRIPTIVE EVENT-DAY MOVES, S&P 500 daily closes (not a forecast) ===")
    from trade_improver.feeder import filter_historical_dates, historical_path

    table = event_day_moves(
        filter_historical_dates(load_close_csv(historical_path())),
        bundled_macro_events().events(),
    )
    print(f"   {'group':<18} {'days':>5} {'mean |move| %':>14} {'median |move| %':>16}")
    for r in table.itertuples(index=False):
        print(f"   {r.group:<18} {r.days:>5} {r.mean_abs_move_pct:>14.3f} {r.median_abs_move_pct:>16.3f}")
    print("   Baseline for comparison = days with no listed event. Descriptive only.")


def modes_part() -> None:
    from datetime import timedelta

    from event_filter import TradeWindow, fallback_mode
    from event_filter.compare import compare_modes, format_comparison
    from event_filter.pipeline import average_only
    from event_filter.similarity import event_profile, rerank_by_event_similarity

    events = bundled_macro_events().events()
    chains = SyntheticChainProvider()
    scanner_windows = [candidate_window(c, chains.as_of) for c in scan(chains)]
    data, _ = load_feasibility_data(
        ROOT / "data" / "sample" / "feasibility_ohlcv.csv",
        ROOT / "data" / "sample" / "feasibility_events.csv",
    )
    idx = pd.DatetimeIndex(data.index)
    today = len(idx) - 1
    cands = [
        i for i in range(today)
        if idx[i] >= idx[today] - pd.DateOffset(years=5) and i + 12 < today + 1
    ]
    history = []
    for i in cands:
        day = idx[i].date()
        history.append(TradeWindow(day, day + timedelta(days=35)))
    print("=== NAMED EVENT MODES (official dates) ===")
    print("Current scanner candidates:")
    print(format_comparison(compare_modes(scanner_windows, events)))
    print("Historical candidate days:")
    print(format_comparison(compare_modes(history, events)))
    print(f"   These are alternative configurations; none is ranked. Fallback: {fallback_mode()}.")
    print("   Scanner: add --event-mode NAME to --event-filter to select one.")
    mode = "entry_window"
    f = EventFilter(events)
    kept, _ = average_only(idx, cands, f, mode=mode)
    profile = event_profile(idx[today], events, f, mode=mode)
    ranked = rerank_by_event_similarity(idx, today, cands, events, f, mode=mode)
    print(
        f"   Consistency check for {mode}: pipeline keeps {len(kept)} historical days; "
        f"today is {'AVERAGE' if profile.is_average else 'SPECIAL'}; "
        f"similarity keeps {len(ranked)}."
    )


def main() -> None:
    if "--modes" in sys.argv[1:]:
        modes_part()
        return
    scanner_part()
    print()
    pipeline_part()
    print()
    impact_part()
    print()
    similarity_part()



def similarity_part() -> None:
    from event_filter.similarity import event_profile, rerank_by_event_similarity
    from trade_improver.condor_usecase import run_usecase
    from trade_improver.synthetic import SIMILARITY_WEIGHTS

    data, calendar = load_feasibility_data(
        ROOT / "data" / "sample" / "feasibility_ohlcv.csv",
        ROOT / "data" / "sample" / "feasibility_events.csv",
    )
    idx = pd.DatetimeIndex(data.index)
    today = len(idx) - 1
    result = run_usecase(data, n_similar=50, years=5, calendar=calendar,
                         similarity_weights=SIMILARITY_WEIGHTS)
    analogues = [i for i, _ in result.similar]
    events = bundled_macro_events().events()
    event_filter = EventFilter(events)
    profile = event_profile(idx[today], events, event_filter)
    ranked = rerank_by_event_similarity(idx, today, analogues, events, event_filter)
    print("=== 4. EVENT SIMILARITY AMONG AVERAGE DAYS (official dates) ===")
    print(
        f"   Today {idx[today]:%Y-%m-%d}: {'AVERAGE' if profile.is_average else 'SPECIAL'} day; "
        f"nearest major event {profile.nearest_type}, {profile.phase} it, "
        f"{profile.distance} trading days away"
    )
    print(
        f"   Existing similar days: {len(analogues)}; AVERAGE days among them: {len(ranked)} "
        f"(SPECIAL days dropped)"
    )
    print(f"   {'date':<12} {'score':>6}  {'type':>5} {'phase':>6} {'impact':>6} {'minor':>6}")
    for i, score, b in ranked[:5]:
        print(
            f"   {idx[i]:%Y-%m-%d}  {score:>6.3f}  {b['nearest_event_type']:>5.2f} "
            f"{b['phase']:>6.2f} {b['impact']:>6.2f} {b['minor_density']:>6.2f}"
        )
    print("   Weights are initial assumptions to be validated. Opt-in; default matching unchanged.")


if __name__ == "__main__":
    main()
