"""Run several event modes on the same windows and count AVERAGE / SPECIAL."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from .events import Event, TradeWindow
from .modes import filter_for_mode, get_mode, list_modes


@dataclass(frozen=True)
class ModeComparison:
    mode: str
    description: str
    total: int
    average: int
    special: int

    @property
    def special_share(self) -> float:
        return self.special / self.total if self.total else 0.0


def compare_modes(
    windows: Iterable[TradeWindow],
    events: Iterable[Event],
    modes: Sequence[str] | str | None = None,
) -> list[ModeComparison]:
    """Compare named modes on the same windows. None or "all" means every mode."""
    windows = list(windows)
    events = list(events)
    if modes is None or modes == "all":
        names = [m.name for m in list_modes()]
    elif isinstance(modes, str):
        names = [m.strip() for m in modes.split(",") if m.strip()]
        if not names:
            raise ValueError("No event modes given.")
    else:
        names = list(modes)
    rows = []
    for name in names:
        definition = get_mode(name)
        f = filter_for_mode(events, definition.name)
        special = sum(1 for w in windows if f.check(w).blocked)
        rows.append(
            ModeComparison(
                definition.name,
                definition.description,
                len(windows),
                len(windows) - special,
                special,
            )
        )
    return rows


def format_comparison(rows: Sequence[ModeComparison], indent: str = "   ") -> str:
    width = max([4] + [len(r.mode) for r in rows])
    lines = [
        f"{indent}{'mode':<{width}}  {'total':>5}  {'AVERAGE':>7}  {'SPECIAL':>7}  {'SPECIAL %':>9}"
    ]
    for r in rows:
        lines.append(
            f"{indent}{r.mode:<{width}}  {r.total:>5}  {r.average:>7}  "
            f"{r.special:>7}  {r.special_share:>9.1%}"
        )
    return "\n".join(lines)
