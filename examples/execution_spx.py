"""Walk-forward condor evaluation under the mid-price and realistic execution models.

Re-runs the walk-forward out-of-sample check with the original mid-price fills
and with the execution model in config/execution.json (modeled bid/ask spread,
per-contract commissions, trade-through limit fills, optional legging).
Option prices are MODELED; the spread and commissions are assumptions.

Usage (from the repository root):
    PYTHONPATH=src python examples/execution_spx.py
    PYTHONPATH=src python examples/execution_spx.py --fill-window 3 --leg-mode independent
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from trade_improver.actions import Stage, enumerate_actions  # noqa: E402
from trade_improver.backtest import DEFAULT_EXIT  # noqa: E402
from trade_improver.condor_usecase import (  # noqa: E402
    LIMIT_STEP,
    STRIKE_STEP,
    prepare_features,
    scan_condor,
    with_iv_proxy,
)
from trade_improver.feeder import historical_path, load_historical_ohlcv  # noqa: E402
from trade_improver.execution import DEFAULT_EXECUTION, LEG_MODES, simulate_realistic_entry  # noqa: E402
from trade_improver.walk_forward import assert_no_look_ahead, run_walk_forward_eval  # noqa: E402

DATA = historical_path()


def fill_status_counts(data, decisions, execution) -> dict:
    """Count filled / partial / unfilled outcomes of the chosen shift on test signals."""
    features = prepare_features(data)
    priced = with_iv_proxy(data, features)
    by_name = {a.name: a for a in enumerate_actions(Stage.ENTRY)}
    counts = {"filled": 0, "partial": 0, "unfilled": 0}
    limit_counts = {"filled": 0, "partial": 0, "unfilled": 0}
    for row in decisions.itertuples():
        signal = scan_condor(priced, features, int(row.day))
        res = simulate_realistic_entry(priced, signal, by_name[row.chosen], execution,
                                       limit_step=LIMIT_STEP, strike_step=STRIKE_STEP)
        counts[res.status] += 1
        if "limit" in row.chosen:
            limit_counts[res.status] += 1
    return {"all": counts, "limit_shifts": limit_counts}


def line(label, s) -> str:
    fx = s["fixed"]
    return (
        f"{label:<34}{s['beat']:>8.1%}{s['mean_chosen']:>+10.2f}{s['mean_unchanged']:>+11.2f}"
        f"{fx['strike_up']['beat']:>10.1%}{fx['strike_up']['mean_pnl']:>+10.2f}"
        f"{s['mean_diff']:>+9.2f}   [{s['diff_ci_low']:+.2f}, {s['diff_ci_high']:+.2f}]"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fill-window", type=int, default=DEFAULT_EXECUTION.fill_window_days)
    parser.add_argument("--leg-mode", choices=LEG_MODES, default=DEFAULT_EXECUTION.leg_mode)
    parser.add_argument("--half-spread", type=float, default=DEFAULT_EXECUTION.half_spread_per_leg)
    args = parser.parse_args()
    if not DATA.exists():
        raise SystemExit(f"Missing {DATA}. See README for the data source.")
    data = load_historical_ohlcv()
    realistic = replace(DEFAULT_EXECUTION, model="realistic", fill_window_days=args.fill_window,
                        leg_mode=args.leg_mode, half_spread_per_leg=args.half_spread)

    mid = run_walk_forward_eval(data)
    real = run_walk_forward_eval(data, execution=realistic)
    assert_no_look_ahead(mid)
    assert_no_look_ahead(real)
    dec = mid.decisions
    print("WALK-FORWARD EVALUATION UNDER TWO EXECUTION MODELS - SPX IRON CONDOR")
    print("HONESTY: real SPX daily index data; option prices MODELED (toy Black-Scholes);")
    print("spread, commissions and fill rules are assumptions. Not real trading performance.")
    print(f"Test signals: {len(dec)}; {dec['date'].min():%Y-%m-%d} to {dec['date'].max():%Y-%m-%d}")
    print(f"Realistic model: half-spread/leg {realistic.half_spread_per_leg:.2f} at vol <= "
          f"{realistic.reference_vol:.2f}, scaled by vol; commission "
          f"{realistic.commission_per_contract:.2f} per contract per leg per side; "
          f"trade-through {realistic.trade_through:.2f}; fill window {realistic.fill_window_days}; "
          f"leg mode {realistic.leg_mode}")
    print()
    print(f"{'execution':<34}{'beat':>8}{'chosen':>10}{'unchanged':>11}"
          f"{'up beat':>10}{'up mean':>10}{'diff':>9}   diff 95% CI")
    print(line("mid (original)", mid.summary))
    print(line("realistic", real.summary))
    print()
    print("beat = chosen shift beat unchanged; up = always strike_up; diff = chosen - unchanged.")
    counts = fill_status_counts(data, real.decisions, realistic)
    for key, c in counts.items():
        total = sum(c.values())
        print(f"Fill status of the chosen shift, {key} ({total} signals): "
              f"filled {c['filled']}, partial {c['partial']}, unfilled {c['unfilled']}")
    print()
    print(f"Reminder: consecutive daily signals overlap (trades last about {DEFAULT_EXIT} days).")


if __name__ == "__main__":
    main()
