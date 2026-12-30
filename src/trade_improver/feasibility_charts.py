# SYNTHETIC, illustrative sample data with a DELIBERATELY EMBEDDED pattern.
# Synthetic prices, events, Greeks and greed index. NOT real market data or performance.
# Planted pattern: wait_2d usually helps between major events at neutral greed;
# the edge is not planted near major events or at extreme greed/fear.
"""Charts for the synthetic feasibility demo."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .data import MarketCalendar

FOOTER = "SYNTHETIC illustrative sample data with a planted pattern — not real market data or trading performance."
BLUE = "#32678f"
GREEN = "#138a72"
ORANGE = "#d97732"
GRAY = "#a7b0b8"
RED = "#b65050"


def _save(fig, path: Path) -> Path:
    fig.text(0.5, 0.018, FOOTER, ha="center", va="bottom", fontsize=10 if fig.get_figwidth() > 10 else 8, color="#5b3030", weight="bold")
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    return path


def _clean(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#b8c0c6")
    ax.tick_params(colors="#303840", labelsize=10)


def save_charts(
    out_dir: Path,
    data: pd.DataFrame,
    features: pd.DataFrame,
    calendar: MarketCalendar,
    between,
    near,
    history: pd.DataFrame,
    event_interval: int,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
        }
    )
    paths = []

    # 1. Ranking between major events.
    table = between.table.copy()
    shifts = table[table["action"] != "unchanged"].sort_values(
        ["beat_unchanged", "mean_pnl"], ascending=[True, True]
    )
    decision = between.decision.name if between.decision is not None else "none"
    colors = [
        GREEN if a == "wait_2d" else ORANGE if a == decision else BLUE
        for a in shifts["action"]
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 10), sharey=True)
    y = np.arange(len(shifts))
    ax1.barh(y, shifts["beat_unchanged"] * 100, color=colors, height=0.72)
    ax2.barh(y, shifts["mean_pnl"], color=colors, height=0.72)
    ax1.set_yticks(y, shifts["action"].tolist())
    ax1.set_xlabel("Historical signals where shift beat unchanged (%)")
    ax2.set_xlabel("Mean modeled P&L per share")
    ax1.set_xlim(0, 105)
    ax1.set_title("Consistency of improvement")
    ax2.set_title("Average outcome")
    base = float(table.loc[table["action"] == "unchanged", "mean_pnl"].iloc[0])
    ax2.axvline(base, color="#333333", linestyle="--", linewidth=1.3, clip_on=True, label=f"Unchanged signal ({base:+.2f})")
    ax2.axvline(0, color="#888888", linewidth=0.8)
    for ax in (ax1, ax2):
        _clean(ax)
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
    handles = [
        Patch(color=GREEN, label="Planted shift: wait_2d"),
        Patch(color=BLUE, label="Other shifts"),
    ]
    if decision not in ("wait_2d", "unchanged", "none"):
        handles.append(Patch(color=ORANGE, label=f"Pipeline selection: {decision}"))
    handles.append(Line2D([0], [0], color="#333333", linestyle="--", label=f"Unchanged signal ({base:+.2f})"))
    fig.suptitle("Shift-action ranking between major events", fontsize=17, weight="bold", y=0.98)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.55, 0.948), ncol=len(handles), frameon=False)
    fig.tight_layout(rect=(0, 0.045, 1, 0.91))
    paths.append(_save(fig, out_dir / "01_shift_action_ranking.png"))

    # 2. Recent timeline and per-signal improvement.
    start = max(0, len(data) - 8 * event_interval)
    view = data.iloc[start:]
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(13, 7.5), sharex=True, gridspec_kw={"height_ratios": [2.1, 1.2]}
    )
    phases = features["days_since_event"].to_numpy()
    near_mask = (phases <= 1) | (phases >= event_interval - 2)

    # Shade contiguous between-event intervals, using midpoints between dates.
    idx = list(range(start, len(data)))
    segment_start = None
    for pos, i in enumerate(idx + [len(data)]):
        calm = i < len(data) and not near_mask[i]
        if calm and segment_start is None:
            segment_start = i
        if not calm and segment_start is not None:
            end = i - 1
            left = pd.Timestamp(data.index[segment_start]) - pd.Timedelta(hours=12)
            right = pd.Timestamp(data.index[end]) + pd.Timedelta(hours=12)
            for ax in (top, bottom):
                ax.axvspan(left, right, color=GREEN, alpha=0.11, linewidth=0)
            segment_start = None

    top.plot(view.index, view["close"], color="#294c68", linewidth=1.6, label="Synthetic index close")
    for event in calendar.events:
        if view.index[0] <= event.date <= view.index[-1]:
            for ax in (top, bottom):
                ax.axvline(event.date, color=ORANGE, linestyle="--", linewidth=1.2, alpha=0.9)

    h = history[history["date"] >= view.index[0]].copy()
    delta = h["wait_2d"] - h["unchanged"]
    bottom.bar(
        h["date"],
        delta,
        width=1.0,
        color=[ORANGE if n else GREEN for n in h["near"]],
    )
    bottom.axhline(0, color="#555555", linewidth=0.8)
    top.set_ylabel("Synthetic index level (points)")
    bottom.set_ylabel("Change in modeled P&L per share")
    bottom.set_xlabel("Date (synthetic business-day calendar)")
    top.set_title("Synthetic price around major events")
    bottom.set_title("Effect of waiting 2 trading days, by signal date")
    handles = [
        Line2D([0], [0], color="#294c68", linewidth=1.8, label="Synthetic index close"),
        Line2D([0], [0], color=ORANGE, linestyle="--", linewidth=1.3, label="Synthetic major event"),
        Patch(facecolor=GREEN, alpha=0.18, label="Between-event window"),
        Patch(color=GREEN, label="Between-event signal"),
        Patch(color=ORANGE, label="Near-event signal"),
    ]
    top.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=True, fontsize=9)
    ymin, ymax = top.get_ylim()
    top.set_ylim(ymin, ymax + (ymax - ymin) * 0.24)
    bottom.xaxis.set_major_locator(mdates.MonthLocator())
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    for ax in (top, bottom):
        _clean(ax)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.suptitle("Event timeline: the planted edge is between major events", fontsize=16, weight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    paths.append(_save(fig, out_dir / "02_event_timeline.png"))

    # 3. Contrast between the two pipeline runs.
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 5.6))
    names = ["Between major events", "Near a major event"]
    results = [between, near]
    unchanged = [float(r.table.set_index("action").loc["unchanged", "mean_pnl"]) for r in results]
    waited = [float(r.table.set_index("action").loc["wait_2d", "mean_pnl"]) for r in results]
    beats = [float(r.table.set_index("action").loc["wait_2d", "beat_unchanged"]) * 100 for r in results]
    x = np.arange(2)
    width = 0.34
    b1 = left.bar(x - width / 2, unchanged, width, color=GRAY, label="Unchanged signal")
    b2 = left.bar(x + width / 2, waited, width, color=GREEN, label="wait_2d")
    left.bar_label(b1, fmt="%+.2f", padding=3, fontsize=10)
    left.bar_label(b2, fmt="%+.2f", padding=3, fontsize=10)
    left.set_xticks(x, names)
    left.set_ylabel("Mean modeled P&L per share")
    left.set_title("Outcomes on matched historical days")
    left.axhline(0, color="#555555", linewidth=0.8)
    left.legend(frameon=False, loc="upper right")
    upper = max(unchanged + waited + [0])
    lower = min(unchanged + waited + [0])
    left.set_ylim(lower - 0.8 if lower < 0 else 0, upper * 1.28 + 0.3)

    bars = right.bar(x, beats, width=0.5, color=[GREEN, ORANGE])
    right.bar_label(bars, labels=[f"{v:.0f}%" for v in beats], padding=3, fontsize=11)
    right.axhline(50, color="#555555", linestyle="--", linewidth=1, label="50% of signals")
    right.set_xticks(x, names)
    right.set_ylim(0, 108)
    right.set_ylabel("Signals where wait_2d beat unchanged (%)")
    right.set_title("Consistency of wait_2d")
    right.legend(frameon=False, loc="upper right")
    for ax in (left, right):
        _clean(ax)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.suptitle("Regime contrast: between events vs near an event", fontsize=16, weight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    paths.append(_save(fig, out_dir / "03_regime_contrast.png"))

    # 4. Sentiment bands at the same between-event offset.
    target = history[history["offset"] == 4]
    bands = [
        ("Fear (<35)", target["greed_index"] < 35),
        ("Neutral (35-65)", target["greed_index"].between(35, 65)),
        ("Greed (>65)", target["greed_index"] > 65),
    ]
    values, counts = [], []
    for _, mask in bands:
        group = target[mask]
        values.append(float((group["wait_2d"] - group["unchanged"]).mean()) if len(group) else 0.0)
        counts.append(len(group))
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    bars = ax.bar(
        [name for name, _ in bands],
        values,
        width=0.55,
        color=[GRAY, GREEN, GRAY],
    )
    ax.axhline(0, color="#555555", linewidth=0.8)
    span = max([abs(v) for v in values] + [1])
    for bar, value, count in zip(bars, values, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + (0.04 * span if value >= 0 else -0.04 * span),
            f"{value:+.2f}  (n={count})",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=10,
        )
    ax.set_ylim(min(0, min(values)) - 0.2 * span, max(0, max(values)) + 0.2 * span)
    ax.set_xlabel("Synthetic greed index (0–100)")
    ax.set_ylabel("wait_2d minus unchanged mean modeled P&L per share")
    ax.set_title("Between-event outcome by greed-index band", pad=14)
    ax.legend(
        handles=[
            Patch(color=GREEN, label="Neutral greed: planted regime"),
            Patch(color=GRAY, label="Extreme fear or greed: control"),
        ],
        frameon=False,
        loc="upper right",
    )
    _clean(ax)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    paths.append(_save(fig, out_dir / "04_greed_index_bands.png"))
    return paths
