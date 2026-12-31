"""Baseline and significance comparison for the walk-forward shift choice.

HONESTY
-------
* Every number is out-of-sample in time: the improver's shift for a test day
  comes from the walk-forward run (walk_forward.py), which uses only earlier
  days. Baselines are fixed rules that use no data at all, or a random shift.
* Option prices are MODELED (toy Black-Scholes). With the realistic execution
  model the spread and commissions are assumptions, not observed quotes.
* Consecutive daily signals hold overlapping trades, so test days are not
  independent. Confidence intervals therefore use a moving-block bootstrap
  (blocks of consecutive test signals), and the paired tests are repeated on a
  subsample spaced one trade lifecycle apart.

Compared rules, all scored on the same test signals:
* improver: the shift chosen by analogue matching;
* unchanged: the base signal as is;
* always_strike_up, always_wait_1d: fixed shifts;
* random_shift: one shift drawn uniformly per test signal (seeded), plus the
  exact expectation over a uniform random shift.

For each rule: mean P&L per signal with a block-bootstrap CI, win rate
(P&L > 0), and the share of signals on which it beats the unchanged signal.
For the improver against each baseline: mean paired difference with a
block-bootstrap CI, a two-sided Wilcoxon signed-rank test (scipy) and a
two-sided sign test (scipy), on all signals and on the spaced subsample.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from config.loader import load_settings, require

from .backtest import DEFAULT_EXIT

_DEFAULTS = {
    "bootstrap_samples": 5000,
    "block_length": DEFAULT_EXIT,
    "confidence": 0.95,
    "spaced_step": DEFAULT_EXIT,
    "random_seed": 7,
}


def load_evaluation_config(path=None) -> dict:
    def validate(c):
        require(0.5 < c["confidence"] < 1, "confidence must be between 0.5 and 1")

    return load_settings(
        "evaluation",
        dict(_DEFAULTS),
        path,
        bounds={
            "bootstrap_samples": (100, None),
            "block_length": (1, None),
            "spaced_step": (1, None),
            "random_seed": (0, None),
        },
        validate=validate,
    )


_CONFIG = load_evaluation_config()

FIXED_BASELINES = {
    "unchanged": "unchanged",
    "always_strike_up": "strike_up",
    "always_wait_1d": "wait_1d",
}


def block_bootstrap_means(
    values: np.ndarray,
    *,
    samples: int = _CONFIG["bootstrap_samples"],
    block_length: int = _CONFIG["block_length"],
    seed: int = _CONFIG["random_seed"],
) -> np.ndarray:
    """Moving-block bootstrap distribution of the mean of a time-ordered series."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n == 0:
        raise ValueError("Cannot bootstrap an empty series.")
    block = min(block_length, n)
    n_blocks = int(np.ceil(n / block))
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n - block + 1, size=(samples, n_blocks))
    offsets = np.arange(block)
    idx = (starts[:, :, None] + offsets[None, None, :]).reshape(samples, -1)[:, :n]
    return values[idx].mean(axis=1)


def _ci(boots: np.ndarray, confidence: float) -> tuple[float, float]:
    alpha = (1 - confidence) / 2
    return float(np.quantile(boots, alpha)), float(np.quantile(boots, 1 - alpha))


def paired_comparison(
    a: np.ndarray,
    b: np.ndarray,
    *,
    samples: int = _CONFIG["bootstrap_samples"],
    block_length: int = _CONFIG["block_length"],
    confidence: float = _CONFIG["confidence"],
    seed: int = _CONFIG["random_seed"],
) -> dict:
    """Paired comparison of per-signal outcomes a (improver) and b (baseline)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    diff = a - b
    boots = block_bootstrap_means(diff, samples=samples, block_length=block_length, seed=seed)
    low, high = _ci(boots, confidence)
    nonzero = diff[np.abs(diff) > 1e-12]
    wins = int(np.sum(nonzero > 0))
    if len(nonzero) == 0:
        wilcoxon_p = 1.0
        sign_p = 1.0
    else:
        wilcoxon_p = float(stats.wilcoxon(nonzero, alternative="two-sided").pvalue)
        sign_p = float(stats.binomtest(wins, len(nonzero), 0.5).pvalue)
    return {
        "n": int(len(diff)),
        "mean_diff": float(diff.mean()),
        "ci_low": low,
        "ci_high": high,
        "improver_better": float(np.mean(diff > 1e-12)),
        "improver_worse": float(np.mean(diff < -1e-12)),
        "tie": float(np.mean(np.abs(diff) <= 1e-12)),
        "wilcoxon_p": wilcoxon_p,
        "sign_p": sign_p,
    }


@dataclass
class ComparisonResult:
    rules: pd.DataFrame
    paired_all: pd.DataFrame
    paired_spaced: pd.DataFrame
    outcomes: pd.DataFrame  # per test signal, one column per rule
    settings: dict
    fixed_ranking: pd.DataFrame  # every fixed shift by mean P&L (hindsight)
    decomposition: pd.DataFrame  # improver vs always_strike_up, limit vs non-limit choices


def compare_rules(
    result,
    *,
    execution=None,
    samples: int = _CONFIG["bootstrap_samples"],
    block_length: int = _CONFIG["block_length"],
    confidence: float = _CONFIG["confidence"],
    spaced_step: int = _CONFIG["spaced_step"],
    seed: int = _CONFIG["random_seed"],
) -> ComparisonResult:
    """Compare the walk-forward improver with simple rules on the same test signals.

    execution must be the ExecutionConfig used to produce the result (or None
    for mid fills); it is only used to label the output.
    """
    decisions = result.decisions.sort_values("day")
    if decisions.empty:
        raise ValueError("The walk-forward result has no test signals.")
    pnl = result.outcomes
    days = decisions["day"].to_numpy()
    base = decisions["unchanged_pnl"].to_numpy(dtype=float)

    cols: dict[str, np.ndarray] = {"improver": decisions["chosen_pnl"].to_numpy(dtype=float)}
    for label, action in FIXED_BASELINES.items():
        if action not in pnl.columns:
            raise ValueError(f"Outcome table has no action {action!r}.")
        cols[label] = pnl.loc[days, action].to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    names = list(pnl.columns)
    picks = rng.choice(names, size=len(days))
    cols["random_shift"] = np.array([pnl.at[d, a] for d, a in zip(days, picks)], dtype=float)
    cols["random_shift_expected"] = pnl.loc[days, names].to_numpy(dtype=float).mean(axis=1)
    outcomes = pd.DataFrame(cols, index=pd.DatetimeIndex(decisions["date"], name="date"))
    outcomes["fold"] = decisions["fold"].to_numpy()
    outcomes["chosen"] = decisions["chosen"].to_numpy()

    rows = []
    for label in cols:
        v = cols[label]
        low, high = _ci(block_bootstrap_means(v, samples=samples, block_length=block_length,
                                              seed=seed), confidence)
        rows.append({
            "rule": label,
            "signals": int(len(v)),
            "mean_pnl": float(v.mean()),
            "ci_low": low,
            "ci_high": high,
            "win_rate": float(np.mean(v > 1e-12)),
            "beat_unchanged": float(np.mean(v > base + 1e-12)),
        })
    rules = pd.DataFrame(rows)

    paired_rows, spaced_rows = [], []
    for label in cols:
        if label == "improver":
            continue
        c = paired_comparison(cols["improver"], cols[label], samples=samples,
                              block_length=block_length, confidence=confidence, seed=seed)
        paired_rows.append({"baseline": label, **c})
        c = paired_comparison(cols["improver"][::spaced_step], cols[label][::spaced_step],
                              samples=samples, block_length=1, confidence=confidence, seed=seed)
        spaced_rows.append({"baseline": label, **c})

    # Every fixed shift ranked by mean P&L. The ranking uses the test period,
    # so "best fixed" is a hindsight benchmark, not a tradable rule.
    fixed_rows = []
    for name in pnl.columns:
        v = pnl.loc[days, name].to_numpy(dtype=float)
        fixed_rows.append({
            "action": name,
            "mean_pnl": float(v.mean()),
            "beat_unchanged": float(np.mean(v > base + 1e-12)),
            "zero_pnl_share": float(np.mean(np.abs(v) <= 1e-12)),
        })
    fixed_ranking = pd.DataFrame(fixed_rows).sort_values(
        "mean_pnl", ascending=False, kind="stable").reset_index(drop=True)
    best_fixed = str(fixed_ranking["action"].iloc[0])
    best_vals = pnl.loc[days, best_fixed].to_numpy(dtype=float)

    # Where does the improver differ from always shifting strikes up? Split the
    # test signals by whether the improver chose a shift that changes the limit.
    limit = outcomes["chosen"].str.contains("limit").to_numpy()
    imp = cols["improver"]
    up = cols["always_strike_up"]
    dec_rows = []
    for label, mask in (("limit shift chosen", limit), ("no limit shift", ~limit)):
        if not mask.any():
            continue
        d = imp[mask] - up[mask]
        lo, hi = _ci(block_bootstrap_means(d, samples=samples, block_length=block_length,
                                           seed=seed), confidence)
        zero = mask & (np.abs(imp) <= 1e-12)
        dec_rows.append({
            "subset": label,
            "signals": int(mask.sum()),
            "mean_improver": float(imp[mask].mean()),
            "mean_strike_up": float(up[mask].mean()),
            "mean_diff": float(d.mean()),
            "ci_low": lo,
            "ci_high": hi,
            "tie_with_strike_up": float(np.mean(np.abs(d) <= 1e-12)),
            "zero_pnl_signals": int(zero.sum()),
            "share_of_total_diff": (float((imp[mask] - up[mask]).sum() / (imp - up).sum())
                                    if abs((imp - up).sum()) > 1e-12 else float("nan")),
        })
    decomposition = pd.DataFrame(dec_rows)
    best_cmp = paired_comparison(imp, best_vals, samples=samples, block_length=block_length,
                                 confidence=confidence, seed=seed)
    best_cmp_spaced = paired_comparison(imp[::spaced_step], best_vals[::spaced_step],
                                        samples=samples, block_length=1,
                                        confidence=confidence, seed=seed)

    return ComparisonResult(
        rules,
        pd.DataFrame(paired_rows),
        pd.DataFrame(spaced_rows),
        outcomes,
        {
            "bootstrap_samples": samples,
            "block_length": block_length,
            "confidence": confidence,
            "spaced_step": spaced_step,
            "random_seed": seed,
            "execution": "mid" if execution is None else execution.model,
            "leg_mode": None if execution is None else execution.leg_mode,
            "fill_window_days": None if execution is None else execution.fill_window_days,
            "best_fixed_by_mean": best_fixed,
            "best_fixed_comparison": best_cmp,
            "best_fixed_comparison_spaced": best_cmp_spaced,
        },
        fixed_ranking,
        decomposition,
    )


def format_comparison(cmp: ComparisonResult, title: str = "") -> str:
    st = cmp.settings
    pct = int(round(st["confidence"] * 100))
    lines = []
    if title:
        lines.append(title)
    ex = st["execution"]
    if ex == "realistic":
        ex += f", leg_mode={st['leg_mode']}, fill_window_days={st['fill_window_days']}"
    lines += [
        f"Execution model: {ex}. Modeled option prices; not real trading performance.",
        f"Block bootstrap: {st['bootstrap_samples']} samples, blocks of {st['block_length']} "
        f"consecutive test signals.",
        "",
        f"{'rule':<24}{'mean P&L':>10}{f'  {pct}% CI':>18}{'win rate':>10}{'beat unch.':>12}",
    ]
    for r in cmp.rules.itertuples():
        beat = "     -" if r.rule == "unchanged" else f"{r.beat_unchanged:>11.1%}"
        lines.append(
            f"{r.rule:<24}{r.mean_pnl:>+10.2f}   [{r.ci_low:+.2f}, {r.ci_high:+.2f}]"
            f"{r.win_rate:>9.1%}{beat:>12}"
        )
    for label, table, note in (
        ("all test signals", cmp.paired_all, "overlapping trades"),
        (f"every {st['spaced_step']}th signal", cmp.paired_spaced, "spaced subsample"),
    ):
        lines += ["", f"Improver minus baseline, {label} ({note}):",
                  f"{'baseline':<24}{'n':>5}{'mean diff':>11}{f'  {pct}% CI':>18}"
                  f"{'better':>8}{'worse':>8}{'Wilcoxon p':>12}{'sign p':>9}"]
        for r in table.itertuples():
            lines.append(
                f"{r.baseline:<24}{r.n:>5}{r.mean_diff:>+11.2f}   [{r.ci_low:+.2f}, {r.ci_high:+.2f}]"
                f"{r.improver_better:>8.1%}{r.improver_worse:>8.1%}{r.wilcoxon_p:>12.4f}"
                f"{r.sign_p:>9.4f}"
            )
    if len(cmp.decomposition):
        lines += ["", "Improver minus always_strike_up, split by the improver's choice:"]
        for r in cmp.decomposition.itertuples():
            lines.append(
                f"  {r.subset:<20} n {r.signals:>4}  improver {r.mean_improver:+.2f}  "
                f"strike_up {r.mean_strike_up:+.2f}  diff {r.mean_diff:+.2f} "
                f"[{r.ci_low:+.2f}, {r.ci_high:+.2f}]  tie {r.tie_with_strike_up:.1%}  "
                f"zero P&L {r.zero_pnl_signals}  share of total diff {r.share_of_total_diff:.1%}"
            )
    best = st["best_fixed_by_mean"]
    c, cs = st["best_fixed_comparison"], st["best_fixed_comparison_spaced"]
    lines += ["", "Fixed shifts ranked by mean P&L (hindsight, test period): " + ", ".join(
        f"{r.action} {r.mean_pnl:+.2f}" for r in cmp.fixed_ranking.head(4).itertuples()
    )]
    lines.append(
        f"Improver minus best fixed ({best}): {c['mean_diff']:+.2f} "
        f"[{c['ci_low']:+.2f}, {c['ci_high']:+.2f}], Wilcoxon p {c['wilcoxon_p']:.4f}; "
        f"spaced n {cs['n']}: {cs['mean_diff']:+.2f} [{cs['ci_low']:+.2f}, {cs['ci_high']:+.2f}], "
        f"Wilcoxon p {cs['wilcoxon_p']:.4f}"
    )
    return "\n".join(lines)
