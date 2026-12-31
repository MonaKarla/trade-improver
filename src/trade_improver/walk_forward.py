"""Walk-forward, out-of-sample evaluation of the condor shift choice.

HONESTY
-------
* The in-sample use case (condor_usecase.run_usecase) scores each shift on the
  same matched days that were used to pick it. This module scores the choice on
  later days that played no part in picking it.
* Option prices and P&L are still MODELED (toy Black-Scholes, realized vol as
  the IV proxy). Out-of-sample here means out-of-sample in time, not real
  trading performance.

Procedure (standard rolling / expanding walk-forward, built with
sklearn.model_selection.TimeSeriesSplit):
1. Split the trading days into successive folds. Each fold has a training
   window, a gap of at least FINAL_EXIT trading days, and the next test window.
   ``mode="rolling"`` keeps the training window at a fixed length
   (max_train_size); ``mode="expanding"`` lets it grow from the first day.
2. For every test day that produced a condor signal, find analogues only among
   training-window days whose full lifecycle was observed before the test day,
   and only days strictly before it.
3. Pick the shift with the same consistency rule as the use case
   (condor_usecase.select_shift), using only those analogues.
4. Apply the picked shift to the test day's own signal and compare its modeled
   P&L with leaving that signal unchanged.
5. Compare with a null: the same picked shifts re-assigned to random test days
   (``shuffle_choice``), or a uniformly random shift per test day
   (``random_shift``). If the choice carries information, the real result beats
   the null.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from config.loader import load_settings, require

from .actions import Action, Stage, enumerate_actions
from .backtest import DEFAULT_EXIT, FINAL_EXIT
from .condor_usecase import (
    SIMILARITY_FEATURES,
    find_similar_days,
    prepare_features,
    scan_condor,
    select_shift,
    simulate_entry_shift,
    with_iv_proxy,
)
from .data import MarketCalendar

MODES = ("rolling", "expanding")
NULL_CHECKS = ("shuffle_choice", "random_shift")


def load_walk_forward_config(path=None) -> dict:
    def validate(c):
        require(c["mode"] in MODES, f"mode must be one of {MODES}")
        require(c["null_check"] in NULL_CHECKS, f"null_check must be one of {NULL_CHECKS}")
        require(c["gap_days"] >= FINAL_EXIT,
                f"gap_days must be >= {FINAL_EXIT} so training outcomes are known before the test window")
        require(c["min_analogues"] <= c["n_similar"], "min_analogues must be <= n_similar")

    return load_settings(
        "walk_forward",
        {
            "mode": "rolling",
            "train_days": 504,
            "test_days": 63,
            "gap_days": FINAL_EXIT,
            "n_similar": 50,
            "min_analogues": 10,
            "null_check": "shuffle_choice",
            "null_samples": 2000,
            "seed": 7,
        },
        path,
        bounds={
            "train_days": (20, None),
            "test_days": (1, None),
            "gap_days": (0, None),
            "n_similar": (1, None),
            "min_analogues": (1, None),
            "null_samples": (1, None),
            "seed": (0, None),
        },
        validate=validate,
    )


_CONFIG = load_walk_forward_config()


@dataclass(frozen=True)
class Fold:
    index: int
    train: np.ndarray  # trading-day positions in the training window
    test: np.ndarray   # trading-day positions in the test window


def make_folds(
    n_days: int,
    *,
    mode: str = _CONFIG["mode"],
    train_days: int = _CONFIG["train_days"],
    test_days: int = _CONFIG["test_days"],
    gap_days: int = _CONFIG["gap_days"],
) -> list[Fold]:
    """Successive train/gap/test folds covering the end of the sample.

    Uses TimeSeriesSplit with a fixed test_size; rolling windows set
    max_train_size=train_days. The number of folds is the largest that keeps
    every training window at least ``train_days`` long.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    usable = n_days - train_days - gap_days
    n_splits = usable // test_days
    if n_splits < 1:
        raise ValueError(
            f"Not enough days ({n_days}) for train_days={train_days}, gap_days={gap_days}, "
            f"test_days={test_days}."
        )
    splitter = TimeSeriesSplit(
        n_splits=n_splits,
        test_size=test_days,
        gap=gap_days,
        max_train_size=train_days if mode == "rolling" else None,
    )
    return [Fold(k, train, test) for k, (train, test) in enumerate(splitter.split(np.arange(n_days)))]


@dataclass
class WalkForwardResult:
    decisions: pd.DataFrame
    folds: list[Fold]
    summary: dict
    outcomes: pd.DataFrame
    config: dict = field(default_factory=dict)


def _outcome_table(priced, signals, actions, execution=None):
    pnl = pd.DataFrame(index=sorted(signals), columns=[a.name for a in actions], dtype=float)
    fill = pnl.copy()
    for day, signal in signals.items():
        for action in actions:
            p, f = simulate_entry_shift(priced, signal, action, execution=execution)
            pnl.at[day, action.name] = p
            fill.at[day, action.name] = float(f)
    return pnl, fill


def _shift_table(pnl, fill, days, actions) -> pd.DataFrame:
    base = pnl.loc[days, "unchanged"].to_numpy(dtype=float)
    rows = []
    for action in actions:
        values = pnl.loc[days, action.name].to_numpy(dtype=float)
        rows.append(
            {
                "action": action.name,
                "mean_pnl": float(values.mean()),
                "beat_unchanged": float(np.mean(values > base + 1e-12)),
                "fill_rate": float(fill.loc[days, action.name].mean()),
                "_action": action,
            }
        )
    return pd.DataFrame(rows)


def run_walk_forward_eval(
    raw: pd.DataFrame,
    *,
    mode: str = _CONFIG["mode"],
    train_days: int = _CONFIG["train_days"],
    test_days: int = _CONFIG["test_days"],
    gap_days: int = _CONFIG["gap_days"],
    n_similar: int = _CONFIG["n_similar"],
    min_analogues: int = _CONFIG["min_analogues"],
    calendar: MarketCalendar | None = None,
    similarity_weights: dict[str, float] | None = None,
    extra_features: pd.DataFrame | None = None,
    execution=None,
) -> WalkForwardResult:
    """Choose a shift for each test day from earlier days only, then score it.

    execution: optional execution.ExecutionConfig used for every outcome, both
    the analogue outcomes that pick the shift and the test-day outcomes that
    score it. None keeps the original mid-price fills.
    """
    if calendar is not None and similarity_weights is None:
        raise ValueError("Provide similarity_weights together with calendar.")
    if gap_days < FINAL_EXIT:
        raise ValueError(f"gap_days must be >= {FINAL_EXIT}.")
    features = prepare_features(raw, calendar=calendar)
    if extra_features is not None:
        for col in extra_features.columns:
            features[col] = extra_features[col].reindex(features.index).to_numpy()
    cols = list(SIMILARITY_FEATURES) if similarity_weights is None else list(similarity_weights)
    missing = [c for c in cols if c not in features.columns]
    if missing:
        raise ValueError("Missing similarity features: " + ", ".join(missing))
    priced = with_iv_proxy(raw, features)
    n = len(priced)
    folds = make_folds(n, mode=mode, train_days=train_days, test_days=test_days, gap_days=gap_days)
    actions = enumerate_actions(Stage.ENTRY)

    finite = np.isfinite(features[cols].to_numpy(dtype=float)).all(axis=1)
    signals: dict[int, object] = {}
    for i in range(n):
        if finite[i] and i + FINAL_EXIT < n:
            s = scan_condor(priced, features, i)
            if s is not None:
                signals[i] = s
    pnl, fill = _outcome_table(priced, signals, actions, execution)

    rows = []
    for fold in folds:
        train_days_in_fold = [int(i) for i in fold.train]
        for d in fold.test:
            d = int(d)
            if d not in signals:
                continue
            analogues = [
                i for i in train_days_in_fold
                if i in signals and i < d and i + FINAL_EXIT <= d
            ]
            row = {
                "fold": fold.index,
                "day": d,
                "date": pd.Timestamp(priced.index[d]),
                "train_start": pd.Timestamp(priced.index[train_days_in_fold[0]]),
                "train_end": pd.Timestamp(priced.index[train_days_in_fold[-1]]),
                "pool": len(analogues),
            }
            if len(analogues) < min_analogues:
                row.update(chosen="unchanged", analogues=0, skipped=True,
                           last_analogue_day=-1, last_analogue_observed=-1)
            else:
                similar = find_similar_days(features, d, analogues, n_similar,
                                            weights=similarity_weights)
                matched = [i for i, _ in similar]
                table = _shift_table(pnl, fill, matched, actions)
                chosen = select_shift(table)
                row.update(chosen=chosen.name, analogues=len(matched), skipped=False,
                           last_analogue_day=max(matched),
                           last_analogue_observed=max(matched) + FINAL_EXIT)
            row["chosen_pnl"] = float(pnl.at[d, row["chosen"]])
            row["unchanged_pnl"] = float(pnl.at[d, "unchanged"])
            rows.append(row)
    decisions = pd.DataFrame(rows)
    summary = summarize(decisions, pnl)
    return WalkForwardResult(
        decisions, folds, summary, pnl,
        {"mode": mode, "train_days": train_days, "test_days": test_days, "gap_days": gap_days,
         "n_similar": n_similar, "min_analogues": min_analogues,
         "execution": "mid" if execution is None else execution.model},
    )


def _rates(chosen: np.ndarray, base: np.ndarray) -> dict:
    diff = chosen - base
    decisive = np.abs(diff) > 1e-12
    return {
        "beat": float(np.mean(diff > 1e-12)),
        "worse": float(np.mean(diff < -1e-12)),
        "tie": float(np.mean(~decisive)),
        "beat_excl_ties": float(np.mean(diff[decisive] > 0)) if decisive.any() else float("nan"),
        "mean_chosen": float(chosen.mean()),
        "mean_unchanged": float(base.mean()),
        "mean_diff": float(diff.mean()),
    }


def summarize(
    decisions: pd.DataFrame,
    pnl: pd.DataFrame,
    *,
    null_check: str = _CONFIG["null_check"],
    null_samples: int = _CONFIG["null_samples"],
    seed: int = _CONFIG["seed"],
) -> dict:
    if decisions.empty:
        return {"test_signals": 0}
    chosen = decisions["chosen_pnl"].to_numpy(dtype=float)
    base = decisions["unchanged_pnl"].to_numpy(dtype=float)
    out = {"test_signals": int(len(decisions)),
           "skipped": int(decisions["skipped"].sum()),
           "chosen_unchanged": int((decisions["chosen"] == "unchanged").sum())}
    out.update(_rates(chosen, base))
    out["choice_counts"] = decisions["chosen"].value_counts().to_dict()

    # Fixed-shift baselines on the same test days: apply one shift every day,
    # with no analogue matching. The best of them is picked with hindsight.
    days_all = decisions["day"].to_numpy()
    fixed = {}
    for name in pnl.columns:
        vals = pnl.loc[days_all, name].to_numpy(dtype=float)
        fixed[name] = {"beat": float(np.mean(vals > base + 1e-12)),
                       "mean_pnl": float(vals.mean()),
                       "mean_diff": float((vals - base).mean())}
    out["fixed"] = fixed
    out["best_fixed_by_diff"] = max(
        (n for n in fixed if n != "unchanged"), key=lambda n: fixed[n]["mean_diff"]
    )
    out["best_fixed_by_beat"] = max(
        (n for n in fixed if n != "unchanged"), key=lambda n: fixed[n]["beat"]
    )

    # Limit shifts can simply not fill; an unfilled order has P&L 0, which beats
    # an unchanged trade that lost money. Report how much of the result is that.
    limit = decisions["chosen"].str.contains("limit").to_numpy()
    unfilled = limit & (np.abs(chosen) < 1e-12)
    out["limit_chosen"] = int(limit.sum())
    out["limit_unfilled"] = int(unfilled.sum())
    total = float((chosen - base).sum())
    out["unfilled_share_of_diff"] = (
        float((chosen - base)[unfilled].sum() / total) if abs(total) > 1e-12 else float("nan")
    )
    kept = ~limit
    out["no_limit_days"] = int(kept.sum())
    if kept.any():
        kr = _rates(chosen[kept], base[kept])
        out["no_limit_beat"] = kr["beat"]
        out["no_limit_mean_diff"] = kr["mean_diff"]

    # Consecutive daily signals overlap (each trade lasts about DEFAULT_EXIT
    # days), so test days are not independent. A subsample spaced DEFAULT_EXIT
    # trading days apart is closer to independent.
    spaced = decisions.iloc[::DEFAULT_EXIT]
    sr = _rates(spaced["chosen_pnl"].to_numpy(dtype=float),
                spaced["unchanged_pnl"].to_numpy(dtype=float))
    out["spaced_signals"] = int(len(spaced))
    out["spaced_beat"] = sr["beat"]
    out["spaced_mean_diff"] = sr["mean_diff"]

    rng = np.random.default_rng(seed)
    days = decisions["day"].to_numpy()
    names = decisions["chosen"].to_numpy()
    action_names = list(pnl.columns)
    null_beat, null_diff = [], []
    for _ in range(null_samples):
        if null_check == "shuffle_choice":
            picked = rng.permutation(names)
        elif null_check == "random_shift":
            picked = rng.choice(action_names, size=len(days))
        else:
            raise ValueError(f"null_check must be one of {NULL_CHECKS}")
        vals = np.array([pnl.at[d, a] for d, a in zip(days, picked)], dtype=float)
        r = _rates(vals, base)
        null_beat.append(r["beat"])
        null_diff.append(r["mean_diff"])
    null_beat = np.array(null_beat)
    null_diff = np.array(null_diff)
    out["null_check"] = null_check
    out["null_samples"] = null_samples
    out["null_beat_mean"] = float(null_beat.mean())
    out["null_beat_p95"] = float(np.quantile(null_beat, 0.95))
    out["null_diff_mean"] = float(null_diff.mean())
    # One-sided: share of null draws at least as good as the observed result.
    out["p_beat"] = float((1 + np.sum(null_beat >= out["beat"] - 1e-12)) / (null_samples + 1))
    out["p_diff"] = float((1 + np.sum(null_diff >= out["mean_diff"] - 1e-12)) / (null_samples + 1))

    # Paired bootstrap over test days for the mean P&L difference.
    diff = chosen - base
    boots = np.array([rng.choice(diff, size=len(diff)).mean() for _ in range(null_samples)])
    out["diff_ci_low"] = float(np.quantile(boots, 0.025))
    out["diff_ci_high"] = float(np.quantile(boots, 0.975))
    return out


def assert_no_look_ahead(result: WalkForwardResult) -> None:
    """Raise AssertionError if any decision used a day not strictly in its past."""
    fold_train = {f.index: set(int(i) for i in f.train) for f in result.folds}
    for row in result.decisions.itertuples():
        if row.skipped:
            continue
        if not row.last_analogue_day < row.day:
            raise AssertionError(f"{row.date}: analogue on or after the test day")
        if row.last_analogue_observed > row.day:
            raise AssertionError(f"{row.date}: analogue outcome observed after the test day")
        if row.last_analogue_day not in fold_train[row.fold]:
            raise AssertionError(f"{row.date}: analogue outside the training window")
