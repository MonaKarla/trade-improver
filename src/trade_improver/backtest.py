"""Chronological walk-forward backtest over historical market data."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable

import pandas as pd

from config.loader import load_settings, require

from .actions import (
    UNCHANGED,
    Action,
    Stage,
    Trade,
    apply_action,
    enumerate_actions,
)
from .analogues import AnalogueMatcher, AnalogueStore, Decision, Outcome, Profile
from .data import MarketCalendar
from .pricing import limit_fills, mark, quote_order
from .state import WARMUP, build_state

# Fixed schedule, in trading days after the signal. Every decision is made at
# a daily close, and the corresponding order is attempted on a later close.
def _validate_schedule(c):
    require(
        1 <= c["adjustment_decision"] < c["exit_decision"]
        < c["default_exit"] <= c["final_exit"],
        "Require 1 <= adjustment_decision < exit_decision < default_exit <= final_exit.",
    )


_SCHEDULE_DEFAULTS = {
    "adjustment_decision": 4,
    "exit_decision": 8,
    "default_exit": 9,
    "final_exit": 12,
}
_EXECUTION_DEFAULTS = {
    "limit_step": 0.10,
    "strike_step": 5.0,
    "cost_per_leg": 0.01,
    "individual_leg_shifts": False,
}


def load_backtest_config(path=None) -> dict:
    def validate(c):
        _validate_schedule(c)
        require(c["limit_step"] > 0 and c["strike_step"] > 0,
                "Adjustment step sizes must be finite and positive.")

    return load_settings(
        "backtest",
        {**_SCHEDULE_DEFAULTS, **_EXECUTION_DEFAULTS},
        path,
        bounds={
            "adjustment_decision": (1, None),
            "exit_decision": (1, None),
            "default_exit": (1, None),
            "final_exit": (1, None),
            "limit_step": (0, None),
            "strike_step": (0, None),
            "cost_per_leg": (0, None),
        },
        validate=validate,
    )


_CONFIG = load_backtest_config()
ADJUSTMENT_DECISION = _CONFIG["adjustment_decision"]
EXIT_DECISION = _CONFIG["exit_decision"]
DEFAULT_EXIT = _CONFIG["default_exit"]
FINAL_EXIT = _CONFIG["final_exit"]

# The callback receives only the history available through the current close.
SignalModel = Callable[[pd.DataFrame], Trade | None]


@dataclass(frozen=True)
class BacktestConfig:
    limit_step: float = _CONFIG["limit_step"]
    strike_step: float = _CONFIG["strike_step"]
    cost_per_leg: float = _CONFIG["cost_per_leg"]  # Per share, each time a leg is opened or closed.
    individual_leg_shifts: bool = _CONFIG["individual_leg_shifts"]

    @classmethod
    def from_config(cls, path=None) -> "BacktestConfig":
        c = load_backtest_config(path)
        return cls(**{key: c[key] for key in _EXECUTION_DEFAULTS})

    def __post_init__(self) -> None:
        if not (0 < self.limit_step < float("inf") and 0 < self.strike_step < float("inf")):
            raise ValueError("Adjustment step sizes must be finite and positive.")
        if not (0 <= self.cost_per_leg < float("inf")):
            raise ValueError("Transaction cost must be finite and non-negative.")


@dataclass(frozen=True)
class Position:
    legs: tuple
    cash: float  # Cumulative signed cash flow, net of costs.


@dataclass
class TradeRun:
    start: int
    seed: Trade
    category: str
    actions: dict[Stage, tuple[Action, ...]]
    profiles: list[Profile] = field(default_factory=list)
    positions: dict[str, Position | None] = field(default_factory=dict)
    decisions: dict[Stage, Decision] = field(default_factory=dict)
    final: dict[str, float] = field(default_factory=dict)
    entry_filled: dict[str, bool] = field(default_factory=dict)


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    store: AnalogueStore


def _category(seed: Trade) -> str:
    return ",".join(
        f"{leg.kind}:{'long' if leg.quantity > 0 else 'short'}" for leg in seed.legs
    )


def run_walk_forward(
    data: pd.DataFrame,
    base_model: SignalModel,
    calendar: MarketCalendar | None = None,
    matcher: AnalogueMatcher | None = None,
    config: BacktestConfig | None = None,
) -> BacktestResult:
    """Compare raw and adjusted trades without using unfinished historical outcomes.

    The historical database is built from the raw-signal trajectory:
    - entry candidates are followed by no adjustment and a default exit;
    - adjustment candidates start from the raw entry and use a default exit;
    - exit candidates start from the raw, unadjusted position.

    The adjusted trajectory makes its own decision at each lifecycle stage,
    using only profiles whose outcomes were known before that decision.
    P&L is expressed per share; overlapping signals are treated independently.
    """
    matcher = matcher or AnalogueMatcher()
    config = config or BacktestConfig()
    calendar = calendar or MarketCalendar()
    store = AnalogueStore()
    pending: list[Profile] = []
    active: dict[int, TradeRun] = {}
    rows: list[dict[str, object]] = []

    def value(legs: tuple, run_seed: Trade, i: int) -> float:
        return mark(legs, run_seed.expiration, pd.Timestamp(data.index[i]), data.iloc[i])[0]

    def cost(legs: tuple) -> float:
        return config.cost_per_leg * sum(abs(leg.quantity) for leg in legs)

    def close(position: Position, seed: Trade, i: int) -> float:
        return position.cash + value(position.legs, seed, i) - cost(position.legs)

    def enter(t: int, seed: Trade, action: Action) -> Position | None:
        order = apply_action(
            seed, action, limit_step=config.limit_step, strike_step=config.strike_step
        )
        i = t + 1 + order.delay
        cash = -value(order.legs, seed, i)
        if not limit_fills(order, cash):
            return None
        return Position(order.legs, cash - cost(order.legs))

    def adjust(t: int, seed: Trade, position: Position, action: Action) -> tuple[Position, bool]:
        if action == UNCHANGED:
            return position, True
        decision_day = t + ADJUSTMENT_DECISION
        current = Trade(position.legs, seed.expiration, 0.0)
        changed = apply_action(
            current,
            action,
            limit_step=config.limit_step,
            strike_step=config.strike_step,
        )
        quoted_roll = value(position.legs, seed, decision_day) - value(
            changed.legs, seed, decision_day
        )
        roll = quote_order(changed, quoted_roll)
        roll = apply_action(
            replace(roll, delay=0),
            Action(limit_steps=action.limit_steps),
            limit_step=config.limit_step,
            strike_step=config.strike_step,
        )
        i = t + ADJUSTMENT_DECISION + 1 + action.delay
        cash = value(position.legs, seed, i) - value(changed.legs, seed, i)
        if not limit_fills(roll, cash):
            return position, False
        fees = cost(position.legs) + cost(changed.legs)
        return Position(changed.legs, position.cash + cash - fees), True

    def exit_position(
        t: int, seed: Trade, position: Position, action: Action
    ) -> tuple[float, bool]:
        decision_day = t + EXIT_DECISION
        current = Trade(position.legs, seed.expiration, 0.0)
        order = quote_order(current, value(position.legs, seed, decision_day))
        order = replace(order, market=True)
        order = apply_action(
            order, action, limit_step=config.limit_step, strike_step=config.strike_step
        )
        i = t + DEFAULT_EXIT + action.delay
        cash = value(position.legs, seed, i)
        if limit_fills(order, cash):
            return close(position, seed, i), True
        # An unfilled exit limit is forced to close at the common final horizon.
        return close(position, seed, t + FINAL_EXIT), False

    def valid_actions(seed: Trade, position: Position | None, stage: Stage) -> tuple[Action, ...]:
        candidates = enumerate_actions(
            stage,
            individual_legs=len(seed.legs) if config.individual_leg_shifts else 0,
        )
        target = seed if position is None else replace(seed, legs=position.legs)
        valid = []
        for action in candidates:
            try:
                apply_action(
                    target,
                    action,
                    limit_step=config.limit_step,
                    strike_step=config.strike_step,
                )
            except ValueError:
                if action == UNCHANGED:
                    raise
                continue
            valid.append(action)
        return tuple(valid)

    for i in range(len(data)):
        remaining = []
        for profile in pending:
            if profile.available_index < i:
                store.add(profile)
            else:
                remaining.append(profile)
        pending = remaining

        # Finish older trades first, then process their lifecycle decisions.
        for offset, stage in (
            (EXIT_DECISION, Stage.EXIT),
            (ADJUSTMENT_DECISION, Stage.ADJUSTMENT),
        ):
            t = i - offset
            run = active.get(t)
            if run is None:
                continue
            seed = run.seed
            raw = run.positions["raw"]
            adjusted = run.positions["adjusted"]

            if stage == Stage.ADJUSTMENT:
                if raw is not None:
                    state = build_state(data, i, raw.legs, seed.expiration, calendar)
                    outcomes = {}
                    for action in valid_actions(seed, raw, stage):
                        p, filled = adjust(t, seed, raw, action)
                        outcomes[action] = Outcome(close(p, seed, t + DEFAULT_EXIT), filled)
                    run.profiles.append(
                        Profile(i, t + FINAL_EXIT, stage, run.category, state, outcomes)
                    )
                if adjusted is not None:
                    state = build_state(data, i, adjusted.legs, seed.expiration, calendar)
                    decision = matcher.choose(
                        store,
                        state,
                        valid_actions(seed, adjusted, stage),
                        decision_index=i,
                        stage=stage,
                        category=run.category,
                    )
                    run.decisions[stage] = decision
                    run.positions["adjusted"], _ = adjust(t, seed, adjusted, decision.action)
            else:
                if raw is not None:
                    state = build_state(data, i, raw.legs, seed.expiration, calendar)
                    outcomes = {
                        action: Outcome(*exit_position(t, seed, raw, action))
                        for action in run.actions[Stage.EXIT]
                    }
                    run.profiles.append(
                        Profile(i, t + FINAL_EXIT, stage, run.category, state, outcomes)
                    )
                    run.final["raw"] = outcomes[UNCHANGED].pnl
                else:
                    run.final["raw"] = 0.0

                adjusted = run.positions["adjusted"]
                if adjusted is not None:
                    state = build_state(data, i, adjusted.legs, seed.expiration, calendar)
                    decision = matcher.choose(
                        store,
                        state,
                        run.actions[Stage.EXIT],
                        decision_index=i,
                        stage=stage,
                        category=run.category,
                    )
                    run.decisions[stage] = decision
                    run.final["adjusted"], _ = exit_position(t, seed, adjusted, decision.action)
                else:
                    run.final["adjusted"] = 0.0

        # Entries are executed on days after the signal. Prepare position state
        # just before the adjustment decision; this does not feed earlier decisions.
        t_entry = i - (ADJUSTMENT_DECISION - 1)
        run = active.get(t_entry)
        if run is not None:
            raw_position = enter(run.start, run.seed, UNCHANGED)
            adjusted_position = enter(run.start, run.seed, run.decisions[Stage.ENTRY].action)
            run.positions = {"raw": raw_position, "adjusted": adjusted_position}
            run.entry_filled = {
                "raw": raw_position is not None,
                "adjusted": adjusted_position is not None,
            }

        final_start = i - FINAL_EXIT
        if final_start in active:
            run = active.pop(final_start)
            pending.extend(run.profiles)
            row: dict[str, object] = {
                "date": data.index[run.start],
                "raw_pnl": run.final["raw"],
                "adjusted_pnl": run.final["adjusted"],
                "raw_filled": run.entry_filled["raw"],
                "adjusted_filled": run.entry_filled["adjusted"],
            }
            for stage in Stage:
                decision = run.decisions.get(stage)
                row[f"{stage.value}_action"] = decision.action.name if decision else "n/a"
                row[f"{stage.value}_analogues"] = decision.neighbours if decision else 0
            rows.append(row)

        if WARMUP <= i and i + FINAL_EXIT < len(data):
            seed = base_model(data.iloc[: i + 1].copy())
            if seed is None:
                continue
            if seed.delay != 0:
                raise ValueError("Base signals must start with delay=0.")
            if seed.expiration <= data.index[i + FINAL_EXIT]:
                raise ValueError("Seed expiration must be after the backtest's final horizon.")
            actions = {
                Stage.ENTRY: valid_actions(seed, None, Stage.ENTRY),
                Stage.EXIT: enumerate_actions(Stage.EXIT),
            }
            run = TradeRun(i, seed, _category(seed), actions)
            state = build_state(data, i, seed.legs, seed.expiration, calendar)
            run.decisions[Stage.ENTRY] = matcher.choose(
                store,
                state,
                actions[Stage.ENTRY],
                decision_index=i,
                stage=Stage.ENTRY,
                category=run.category,
            )
            outcomes = {}
            for action in actions[Stage.ENTRY]:
                position = enter(i, seed, action)
                pnl = 0.0 if position is None else close(position, seed, i + DEFAULT_EXIT)
                outcomes[action] = Outcome(pnl, position is not None)
            run.profiles.append(
                Profile(i, i + FINAL_EXIT, Stage.ENTRY, run.category, state, outcomes)
            )
            active[i] = run

    # These outcomes are now fully observed; include them for subsequent use.
    for profile in pending:
        store.add(profile)

    columns = ["date", "raw_pnl", "adjusted_pnl", "raw_filled", "adjusted_filled"]
    for stage in Stage:
        columns.extend([f"{stage.value}_action", f"{stage.value}_analogues"])
    trades = pd.DataFrame(rows, columns=columns)
    if not trades.empty:
        trades = trades.sort_values("date").reset_index(drop=True)
    return BacktestResult(trades, store)
