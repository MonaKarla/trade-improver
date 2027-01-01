"""Baseline and significance comparison of the walk-forward condor shift choice.

Scores the improver and simple rules (unchanged, always strike_up, always
wait_1d, random shift) on the same out-of-sample test signals, under the
original mid-price fills and under the realistic execution model. Reports mean
P&L per signal with block-bootstrap confidence intervals, win rates, and paired
tests of the improver against each baseline.

Usage (from the repository root):
    PYTHONPATH=src python examples/baseline_comparison_spx.py
    PYTHONPATH=src python examples/baseline_comparison_spx.py --execution mid
    PYTHONPATH=src python examples/baseline_comparison_spx.py --execution realistic --fill-window 3
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from trade_improver.feeder import historical_path, load_historical_ohlcv  # noqa: E402
from trade_improver.evaluation import compare_rules, format_comparison  # noqa: E402
from trade_improver.execution import DEFAULT_EXECUTION, LEG_MODES  # noqa: E402
from trade_improver.walk_forward import assert_no_look_ahead, run_walk_forward_eval  # noqa: E402

DATA = historical_path()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution", choices=("both", "mid", "realistic"), default="both")
    parser.add_argument("--fill-window", type=int, default=DEFAULT_EXECUTION.fill_window_days)
    parser.add_argument("--leg-mode", choices=LEG_MODES, default=DEFAULT_EXECUTION.leg_mode)
    args = parser.parse_args()
    if not DATA.exists():
        raise SystemExit(f"Missing {DATA}. See README for the data source.")
    data = load_historical_ohlcv()
    runs = []
    if args.execution in ("both", "mid"):
        runs.append(("mid-price fills (original)", None))
    if args.execution in ("both", "realistic"):
        runs.append(("realistic execution", replace(
            DEFAULT_EXECUTION, model="realistic",
            fill_window_days=args.fill_window, leg_mode=args.leg_mode)))
    for label, execution in runs:
        result = run_walk_forward_eval(data, execution=execution)
        assert_no_look_ahead(result)
        cmp = compare_rules(result, execution=execution)
        dec = result.decisions
        title = (f"BASELINE COMPARISON - {label}; {len(dec)} test signals, "
                 f"{dec['date'].min():%Y-%m-%d} to {dec['date'].max():%Y-%m-%d}")
        print(format_comparison(cmp, title))
        print()


if __name__ == "__main__":
    main()
