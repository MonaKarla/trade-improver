"""Trade seeds, action enumeration, and action transformations."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from itertools import product
from typing import Literal

import pandas as pd


class Stage(str, Enum):
    ENTRY = "entry"
    ADJUSTMENT = "adjustment"
    EXIT = "exit"


@dataclass(frozen=True)
class Leg:
    kind: Literal["call", "put"]
    strike: float
    quantity: int  # Positive: long. Negative: short.

    def __post_init__(self) -> None:
        if self.kind not in ("call", "put"):
            raise ValueError("Option kind must be 'call' or 'put'.")
        if self.strike <= 0 or self.quantity == 0:
            raise ValueError("A leg needs a positive strike and a nonzero quantity.")


@dataclass(frozen=True)
class Trade:
    """A base signal treated as a seed.

    A debit limit is the maximum amount paid per share; a credit limit is the
    minimum amount received per share. delay is in trading days relative to
    the stage's default execution day.
    """

    legs: tuple[Leg, ...]
    expiration: pd.Timestamp
    limit_price: float
    side: Literal["debit", "credit"] = "debit"
    delay: int = 0
    market: bool = False

    def __post_init__(self) -> None:
        if not self.legs:
            raise ValueError("A trade needs at least one leg.")
        if self.side not in ("debit", "credit"):
            raise ValueError("Side must be 'debit' or 'credit'.")
        if self.limit_price < 0 or self.delay < 0:
            raise ValueError("Limit price and delay cannot be negative.")


@dataclass(frozen=True)
class Action:
    delay: int = 0
    limit_steps: int = 0
    strike_steps: int = 0
    leg_index: int | None = None  # None shifts every leg by the same amount.

    def __post_init__(self) -> None:
        if self.delay not in (0, 1, 2):
            raise ValueError("delay must be 0, 1, or 2 trading days.")
        if self.limit_steps not in (-1, 0, 1) or self.strike_steps not in (-1, 0, 1):
            raise ValueError("Limit and strike steps must be -1, 0, or 1.")
        if self.leg_index is not None and self.leg_index < 0:
            raise ValueError("leg_index cannot be negative.")

    @property
    def name(self) -> str:
        parts: list[str] = []
        if self.delay:
            parts.append(f"wait_{self.delay}d")
        if self.limit_steps:
            parts.append("raise_limit" if self.limit_steps > 0 else "lower_limit")
        if self.strike_steps:
            target = "" if self.leg_index is None else f"_leg{self.leg_index}"
            parts.append(("strike_up" if self.strike_steps > 0 else "strike_down") + target)
        return "+".join(parts) or "unchanged"

    @property
    def complexity(self) -> int:
        return int(bool(self.delay)) + int(bool(self.limit_steps)) + int(bool(self.strike_steps))


UNCHANGED = Action()


def enumerate_actions(
    stage: Stage = Stage.ENTRY,
    individual_legs: int = 0,
) -> tuple[Action, ...]:
    """Enumerate mutually compatible combinations, with the unchanged seed first.

    individual_legs optionally adds shifts to individual legs of a multi-leg
    trade. Adjustment actions must move a strike; an adjustment that changes
    nothing is represented only by UNCHANGED. Exit orders close existing legs,
    so they can change timing and limit price but not strikes.
    """
    actions = [UNCHANGED]

    def add(**kwargs: int | None) -> None:
        action = Action(**kwargs)  # type: ignore[arg-type]
        if action != UNCHANGED:
            if stage == Stage.ADJUSTMENT and action.strike_steps == 0:
                return
            actions.append(action)

    strikes = (0,) if stage == Stage.EXIT else (0, -1, 1)
    for delay, limit, strike in product((0, 1, 2), (0, -1, 1), strikes):
        add(delay=delay, limit_steps=limit, strike_steps=strike)
    if stage != Stage.EXIT:
        for index in range(individual_legs):
            for delay, limit, strike in product((0, 1, 2), (0, -1, 1), (-1, 1)):
                add(delay=delay, limit_steps=limit, strike_steps=strike, leg_index=index)
    return tuple(actions)


def apply_action(
    seed: Trade,
    action: Action,
    *,
    limit_step: float = 0.10,
    strike_step: float = 5.0,
) -> Trade:
    """Apply one action to a seed. The resulting limit is floored at 0.01."""
    if limit_step <= 0 or strike_step <= 0:
        raise ValueError("Adjustment step sizes must be positive.")
    if action == UNCHANGED:
        return seed
    if action.leg_index is not None and action.leg_index >= len(seed.legs):
        raise ValueError("Action refers to a leg that does not exist.")

    legs = tuple(
        replace(leg, strike=leg.strike + action.strike_steps * strike_step)
        if action.leg_index is None or action.leg_index == i
        else leg
        for i, leg in enumerate(seed.legs)
    )
    limit = seed.limit_price
    market = seed.market
    if action.limit_steps:
        limit = max(0.01, round(limit + action.limit_steps * limit_step, 10))
        market = False
    return replace(
        seed,
        legs=legs,
        limit_price=limit,
        delay=seed.delay + action.delay,
        market=market,
    )


def adjust_leg(seed: Trade, index: int, new_leg: Leg) -> Trade:
    """Replace one leg explicitly, for example to change its quantity or type."""
    if not 0 <= index < len(seed.legs):
        raise IndexError("Leg index out of range.")
    legs = list(seed.legs)
    legs[index] = new_leg
    return replace(seed, legs=tuple(legs))
