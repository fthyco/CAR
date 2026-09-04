"""
Search Budget Allocator — stateless core of ASBP.

Combines pluggable signals and an aggregation strategy to produce a
continuous search budget for each MCTS decision.

The allocator is intentionally **model-agnostic** and **stateless**:
it receives (policy, value) as pre-computed inputs and returns a
``BudgetResult`` without any side effects.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from model.rl.search_budget.signals import BudgetSignal
from model.rl.search_budget.aggregators import Aggregator


@dataclass
class BudgetResult:
    """Result of a search budget allocation."""

    searches: int
    """Final allocated search count (clamped to [min, max])."""

    search_utility: float
    """Combined utility score in [0, 1] from the aggregator."""

    signal_values: dict[str, float] = field(default_factory=dict)
    """Per-signal breakdown (name → value) for logging / analysis."""

    time_multiplier: float = 1.0
    """Applied time-pressure multiplier (1.0 if no clock)."""

    raw_budget: float = 0.0
    """Budget before time scaling and clamping."""

    def __repr__(self) -> str:
        sigs = ", ".join(f"{k}={v:.3f}" for k, v in self.signal_values.items())
        return (
            f"BudgetResult(searches={self.searches}, "
            f"utility={self.search_utility:.3f}, "
            f"time_mult={self.time_multiplier:.2f}, "
            f"signals=[{sigs}])"
        )


class SearchBudgetAllocator:
    """
    Stateless allocator that maps (policy, value, legal_mask) to a search
    budget via pluggable signals and aggregation.

    Budget formula (continuous)::

        raw   = min_searches + utility × (max_searches − min_searches)
        final = clamp(raw × time_multiplier, min_searches, max_searches)

    Parameters
    ----------
    signals : list[BudgetSignal]
        Ordered list of signal plugins.
    aggregator : Aggregator
        Strategy for combining signal values.
    min_searches : int
        Minimum search budget (hard floor).
    max_searches : int
        Maximum search budget (hard ceiling).
    time_cfg : dict or None
        Time-management configuration.  Keys::

            critical_fraction   : float (default 0.10)
            critical_multiplier : float (default 0.25)
            low_fraction        : float (default 0.25)
            low_multiplier      : float (default 0.60)

        If None, time management is disabled.
    """

    def __init__(
        self,
        signals: list[BudgetSignal],
        aggregator: Aggregator,
        min_searches: int = 10,
        max_searches: int = 400,
        time_cfg: dict | None = None,
    ):
        self.signals = signals
        self.aggregator = aggregator
        self.min_searches = min_searches
        self.max_searches = max_searches
        self.time_cfg = time_cfg or {}

    def allocate(
        self,
        policy: np.ndarray,
        value: float,
        legal_mask: np.ndarray,
        *,
        remaining_time: float | None = None,
        move_number: int | None = None,
        piece_count: int | None = None,
    ) -> BudgetResult:
        """
        Compute the search budget for a single position.

        Parameters
        ----------
        policy : np.ndarray, shape (action_size,)
            Masked, normalised policy distribution from the NN.
        value : float
            Value head output in [-1, 1].
        legal_mask : np.ndarray, shape (action_size,)
            Binary mask where 1 = legal move.
        remaining_time : float or None
            Remaining time fraction in [0, 1]. None = no time control.
        move_number : int or None
            Current move number (1-indexed).
        piece_count : int or None
            Total pieces on the board (2–32).

        Returns
        -------
        BudgetResult
        """
        if remaining_time is not None:

            remaining_time = float(np.clip(remaining_time, 0.0, 1.0))


        context = {
            "remaining_time": remaining_time,
            "move_number": move_number,
            "piece_count": piece_count,
        }

        signal_values: dict[str, float] = {}
        for signal in self.signals:
            signal_values[signal.name] = signal.compute(
                policy, value, legal_mask, **context
            )


        search_utility = self.aggregator.aggregate(
            signal_values, piece_count=piece_count
        )


        raw_budget = (
            self.min_searches
            + search_utility * (self.max_searches - self.min_searches)
        )


        time_multiplier = self._compute_time_multiplier(remaining_time)
        scaled_budget = raw_budget * time_multiplier


        final = int(round(np.clip(
            scaled_budget, self.min_searches, self.max_searches
        )))

        return BudgetResult(
            searches=final,
            search_utility=search_utility,
            signal_values=signal_values,
            time_multiplier=time_multiplier,
            raw_budget=raw_budget,
        )

    def _compute_time_multiplier(self, remaining_time: float | None) -> float:
        """
        Compute time-pressure multiplier.

        remaining_time should be a fraction in [0.0, 1.0] representing the
        proportion of total game time remaining (1.0 = full time, 0.0 = no time).
        Returns 1.0 if time management is disabled or no clock is provided.
        """
        if remaining_time is None or not self.time_cfg:
            return 1.0

        critical_frac = self.time_cfg.get("critical_fraction", 0.10)
        critical_mult = self.time_cfg.get("critical_multiplier", 0.25)
        low_frac = self.time_cfg.get("low_fraction", 0.25)
        low_mult = self.time_cfg.get("low_multiplier", 0.60)

        if remaining_time <= 0:
            return critical_mult


        frac = min(remaining_time, 1.0)

        if frac < critical_frac:
            return critical_mult
        elif frac < low_frac:

            t = (frac - critical_frac) / (low_frac - critical_frac)
            return critical_mult + t * (low_mult - critical_mult)
        else:

            t = (frac - low_frac) / (1.0 - low_frac)
            return low_mult + t * (1.0 - low_mult)
