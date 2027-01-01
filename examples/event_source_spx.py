"""SPX condor use case and walk-forward check with a selectable event calendar.

    PYTHONPATH=src python examples/event_source_spx.py --event-source real
    PYTHONPATH=src python examples/event_source_spx.py --event-source simulated
    PYTHONPATH=src python examples/event_source_spx.py --event-source real --vix fred
    PYTHONPATH=src python examples/event_source_spx.py --compare

Event sources: none (price-only similarity), simulated (artificial dates),
real (official FOMC and CPI dates). Option prices and P&L are MODELED.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))

from trade_improver.condor_usecase import run_usecase  # noqa: E402
from trade_improver.feeder import historical_path, load_historical_ohlcv  # noqa: E402
from trade_improver.event_sources import (  # noqa: E402
    EVENT_SOURCES,
    VIX_SOURCES,
    similarity_setup,
)
from trade_improver.walk_forward import (  # noqa: E402
    MODES,
    assert_no_look_ahead,
    run_walk_forward_eval,
)
from walk_forward_spx import format_walk_forward  # noqa: E402

DATA = historical_path()


def in_sample_line(data, label, kwargs) -> str:
    res = run_usecase(data, **kwargs)
    table = res.table
    base = table.loc[table["action"] == "unchanged"].iloc[0]
    if res.decision is None or res.decision.name == "unchanged":
        return (f"   in-sample ({label}): no shift passed the consistency rule; "
                f"unchanged mean modeled P&L {base['mean_pnl']:+.2f}")
    row = table.loc[table["action"] == res.decision.name].iloc[0]
    return (f"   in-sample ({label}): best shift {res.decision.name}, beat unchanged "
            f"{row['beat_unchanged']:.0%} on {int(row['signals'])} matched signals, "
            f"mean modeled P&L {row['mean_pnl']:+.2f} vs unchanged {base['mean_pnl']:+.2f}")


def run_one(data, event_source, vix_source, mode) -> None:
    kwargs, calendar, extra, notes = similarity_setup(data, event_source, vix_source)
    label = "; ".join(notes)
    print("=" * 78)
    print(f"EVENT SOURCE: {event_source or 'config default'}; VIX: {vix_source or 'config default'}")
    print(in_sample_line(data, label, kwargs))
    wf_kwargs = {}
    if mode:
        wf_kwargs["mode"] = mode
    if "similarity_weights" in kwargs:
        wf_kwargs["similarity_weights"] = kwargs["similarity_weights"]
    if calendar is not None:
        wf_kwargs["calendar"] = calendar
    if extra is not None:
        wf_kwargs["extra_features"] = extra
    result = run_walk_forward_eval(data, **wf_kwargs)
    assert_no_look_ahead(result)
    print(format_walk_forward(result, label))
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-source", choices=EVENT_SOURCES, default=None)
    parser.add_argument("--vix", dest="vix_source", choices=VIX_SOURCES, default=None)
    parser.add_argument("--mode", choices=MODES, default=None)
    parser.add_argument("--compare", action="store_true",
                        help="run none, simulated, real, and real + VIX")
    args = parser.parse_args()
    data = load_historical_ohlcv()
    if args.compare:
        for ev, vx in (("none", "none"), ("simulated", "none"), ("real", "none"), ("real", "fred")):
            run_one(data, ev, vx, args.mode)
    else:
        run_one(data, args.event_source, args.vix_source, args.mode)


if __name__ == "__main__":
    main()
