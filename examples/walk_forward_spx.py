"""Walk-forward out-of-sample evaluation of the SPX iron-condor shift choice.

For each test day the shift is chosen only from earlier days, then scored on
the test day's own signal against leaving it unchanged. Option prices and P&L
are MODELED with toy Black-Scholes and are not real trading performance.

Usage (from the repository root):
    PYTHONPATH=src python examples/walk_forward_spx.py
    PYTHONPATH=src python examples/walk_forward_spx.py --mode expanding
    PYTHONPATH=src python examples/walk_forward_spx.py --null-check random_shift
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from trade_improver.feeder import historical_path, load_historical_ohlcv  # noqa: E402
from trade_improver.walk_forward import (  # noqa: E402
    MODES,
    NULL_CHECKS,
    assert_no_look_ahead,
    run_walk_forward_eval,
    summarize,
)

DATA = historical_path()


def format_walk_forward(result, label: str = "price-only similarity") -> str:
    s = result.summary
    c = result.config
    dec = result.decisions
    lines = [
        "WALK-FORWARD OUT-OF-SAMPLE EVALUATION - SPX IRON CONDOR",
        "HONESTY: real SPX daily index data; option prices and P&L are MODELED"
        " (toy Black-Scholes). Not real trading performance.",
        f"Similarity: {label}",
        f"Mode: {c['mode']}; training window {c["train_days"]} trading days (minimum for expanding); "
        f"test window {c['test_days']}; gap {c['gap_days']}; {len(result.folds)} folds",
        f"Test period: {dec['date'].min():%Y-%m-%d} to {dec['date'].max():%Y-%m-%d}; "
        f"test days with a condor signal: {s['test_signals']}; "
        f"left unchanged by the rule: {s['chosen_unchanged']}",
        "",
        f"Chosen shift beat unchanged:  {s['beat']:.1%} of test days "
        f"(worse {s['worse']:.1%}, tie {s['tie']:.1%})",
        f"Mean modeled P&L per share:   chosen {s['mean_chosen']:+.2f} vs "
        f"unchanged {s['mean_unchanged']:+.2f} (difference {s['mean_diff']:+.2f}, "
        f"bootstrap 95% CI {s['diff_ci_low']:+.2f} to {s['diff_ci_high']:+.2f})",
        f"Null ({s['null_check']}, {s['null_samples']} draws): beat rate "
        f"{s['null_beat_mean']:.1%} on average, mean difference {s['null_diff_mean']:+.2f}; "
        f"one-sided p = {s["p_beat"]:.4f} (beat rate), {s["p_diff"]:.4f} (mean difference)",
    ]
    fb, fd = s["best_fixed_by_beat"], s["best_fixed_by_diff"]
    lines += [
        f"Fixed baseline, best beat rate (hindsight): {fb} "
        f"{s['fixed'][fb]['beat']:.1%}, mean difference {s['fixed'][fb]['mean_diff']:+.2f}",
        f"Fixed baseline, best mean difference (hindsight): {fd} "
        f"{s['fixed'][fd]['beat']:.1%}, mean difference {s['fixed'][fd]['mean_diff']:+.2f}",
        f"Fixed strike_up: {s['fixed']['strike_up']['beat']:.1%}, "
        f"mean difference {s['fixed']['strike_up']['mean_diff']:+.2f}",
        "",
        f"Days a limit shift was chosen: {s['limit_chosen']}, of which unfilled "
        f"(P&L 0): {s['limit_unfilled']}; unfilled orders account for "
        f"{s['unfilled_share_of_diff']:.0%} of the total difference",
        f"Days without a limit shift ({s['no_limit_days']}): beat "
        f"{s['no_limit_beat']:.1%}, mean difference {s['no_limit_mean_diff']:+.2f}",
        f"Non-overlapping subsample, every 9th test signal ({s['spaced_signals']} days): "
        f"beat {s['spaced_beat']:.1%}, mean difference {s['spaced_mean_diff']:+.2f}",
        "",
        "Most frequent choices: " + ", ".join(
            f"{k} {v}" for k, v in list(s["choice_counts"].items())[:6]
        ),
        "",
        "Per fold (mean difference chosen - unchanged):",
    ]
    for fold, g in dec.groupby("fold"):
        diff = (g["chosen_pnl"] - g["unchanged_pnl"]).mean()
        lines.append(
            f"   fold {fold:>2}  test from {g['date'].min():%Y-%m-%d}  signals {len(g):>3}  "
            f"difference {diff:+.2f}"
        )
    lines += ["", "Reminder: modeled prices only; consecutive daily signals overlap."]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default=None,
                        help="rolling or expanding training window (default: config/walk_forward.json)")
    parser.add_argument("--null-check", choices=NULL_CHECKS, default=None,
                        help="shuffle_choice or random_shift")
    args = parser.parse_args()
    if not DATA.exists():
        raise SystemExit(f"Missing {DATA}. See README for the data source.")
    data = load_historical_ohlcv()
    kwargs = {"mode": args.mode} if args.mode else {}
    result = run_walk_forward_eval(data, **kwargs)
    assert_no_look_ahead(result)
    if args.null_check:
        result.summary = summarize(result.decisions, result.outcomes, null_check=args.null_check)
    print(format_walk_forward(result))


if __name__ == "__main__":
    main()
