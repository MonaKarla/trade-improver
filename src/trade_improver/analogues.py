"""Store historical day profiles and find the nearest historical analogues."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from .actions import UNCHANGED, Action, Stage
from config.loader import load_settings, require

from .state import FEATURE_NAMES


def load_analogues_config(path=None) -> dict:
    def validate(c):
        require(1 <= c["min_neighbours"] <= c["k"], "Require 1 <= min_neighbours <= k.")
        require(any(w > 0 for w in c["weights"].values()),
                "At least one feature weight must be positive.")

    return load_settings(
        "analogues",
        {
            "k": 8,
            "min_neighbours": 3,
            "weights": {name: 1.0 for name in FEATURE_NAMES},
            "max_distance": None,
        },
        path,
        bounds={"k": (1, None), "min_neighbours": (1, None),
                "weights": (0, None), "max_distance": (0, None)},
        nullable={"max_distance": 0.0},
        validate=validate,
    )


_CONFIG = load_analogues_config()


@dataclass(frozen=True)
class Outcome:
    pnl: float
    filled: bool


@dataclass
class Profile:
    """One decision state and the hindsight outcomes of all candidate actions."""

    decision_index: int
    available_index: int
    stage: Stage
    category: str
    state: np.ndarray
    outcomes: dict[Action, Outcome]

    @property
    def baseline(self) -> Outcome:
        return self.outcomes[UNCHANGED]

    def improvement(self, action: Action) -> float:
        return self.outcomes[action].pnl - self.baseline.pnl

    @property
    def best_action(self) -> Action:
        return max(
            self.outcomes,
            key=lambda a: (self.improvement(a), -a.complexity),
        )


@dataclass(frozen=True)
class Decision:
    action: Action
    neighbours: int
    expected_improvement: float


@dataclass
class AnalogueStore:
    profiles: list[Profile] = field(default_factory=list)

    def add(self, profile: Profile) -> None:
        if UNCHANGED not in profile.outcomes:
            raise ValueError("Every profile must include the unchanged baseline.")
        if profile.state.shape != (len(FEATURE_NAMES),):
            raise ValueError("Unexpected state vector shape.")
        if not np.isfinite(profile.state).all():
            raise ValueError("State vector contains non-finite values.")
        if profile.available_index < profile.decision_index:
            raise ValueError("Outcome cannot be available before its decision.")
        stored = profile.state.copy()
        stored.setflags(write=False)
        self.profiles.append(
            Profile(
                profile.decision_index,
                profile.available_index,
                profile.stage,
                profile.category,
                stored,
                dict(profile.outcomes),
            )
        )

    def __len__(self) -> int:
        return len(self.profiles)

    def to_frame(self) -> pd.DataFrame:
        """Flatten to state -> action -> outcome rows, for example to save as CSV."""
        rows = []
        for profile_id, p in enumerate(self.profiles):
            for action, outcome in p.outcomes.items():
                row: dict[str, object] = {
                    "profile_id": profile_id,
                    "decision_index": p.decision_index,
                    "available_index": p.available_index,
                    "stage": p.stage.value,
                    "category": p.category,
                }
                row.update(dict(zip(FEATURE_NAMES, p.state.tolist())))
                row.update(
                    action=action.name,
                    pnl=outcome.pnl,
                    filled=outcome.filled,
                    improvement=p.improvement(action),
                    improved=p.improvement(action) > 0,
                    best_for_day=action == p.best_action,
                )
                rows.append(row)
        return pd.DataFrame(rows)


class AnalogueMatcher:
    """k-nearest neighbours with distance-weighted averaging across neighbours.

    Standardization uses only eligible historical profiles. Lifecycle stages
    and trade categories are matched separately.
    """

    def __init__(
        self,
        k: int = _CONFIG["k"],
        min_neighbours: int = _CONFIG["min_neighbours"],
        weights: Mapping[str, float] | None = None,
        max_distance: float | None = _CONFIG["max_distance"],
    ) -> None:
        if k < 1 or min_neighbours < 1 or min_neighbours > k:
            raise ValueError("Require 1 <= min_neighbours <= k.")
        self.k = k
        self.min_neighbours = min_neighbours
        self.max_distance = max_distance
        self.weights = np.asarray([_CONFIG["weights"][name] for name in FEATURE_NAMES], dtype=float)
        # An explicit weights mapping retains the original baseline of 1.0
        # for every feature it does not mention.
        if weights:
            self.weights = np.ones(len(FEATURE_NAMES), dtype=float)
        for name, weight in (weights or {}).items():
            if name not in FEATURE_NAMES:
                raise ValueError(f"Unknown feature: {name}")
            if not np.isfinite(weight) or weight < 0:
                raise ValueError("Feature weights must be finite and non-negative.")
            self.weights[FEATURE_NAMES.index(name)] = weight
        if not self.weights.any():
            raise ValueError("At least one feature weight must be positive.")

    def nearest(
        self,
        store: AnalogueStore,
        state: np.ndarray,
        *,
        decision_index: int,
        stage: Stage,
        category: str,
    ) -> list[tuple[Profile, float]]:
        eligible = [
            p
            for p in store.profiles
            if p.stage == stage
            and p.category == category
            and p.decision_index < decision_index
            and p.available_index < decision_index
        ]
        if not eligible:
            return []
        matrix = np.vstack([p.state for p in eligible])
        mean = matrix.mean(axis=0)
        scale = matrix.std(axis=0)
        scale[scale < 1e-12] = 1.0
        diff = (matrix - state) / scale
        distances = np.sqrt((diff**2 * self.weights).sum(axis=1) / self.weights.sum())
        order = np.argsort(distances, kind="stable")
        result = []
        for i in order:
            distance = float(distances[i])
            if self.max_distance is not None and distance > self.max_distance:
                break
            result.append((eligible[int(i)], distance))
            if len(result) == self.k:
                break
        return result

    def choose(
        self,
        store: AnalogueStore,
        state: np.ndarray,
        actions: Sequence[Action],
        *,
        decision_index: int,
        stage: Stage,
        category: str,
    ) -> Decision:
        neighbours = self.nearest(
            store,
            state,
            decision_index=decision_index,
            stage=stage,
            category=category,
        )
        if len(neighbours) < self.min_neighbours:
            return Decision(UNCHANGED, len(neighbours), 0.0)

        similarities = np.array([1.0 / (1.0 + d**2) for _, d in neighbours])
        best = UNCHANGED
        best_score = 0.0
        best_rank = (0.0, 0)
        for action in actions:
            common = [
                (p, w) for (p, _), w in zip(neighbours, similarities) if action in p.outcomes
            ]
            if len(common) < self.min_neighbours:
                continue
            total = sum(w for _, w in common)
            score = float(sum(w * p.improvement(action) for p, w in common) / total)
            rank = (score, -action.complexity)
            if score > 0 and rank > best_rank:
                best, best_score, best_rank = action, score, rank
        return Decision(best, len(neighbours), best_score)
