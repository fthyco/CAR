"""
Aggregation Strategies — combine multiple signal values into a single
search utility score.

Each strategy takes a dictionary of ``{signal_name: value}`` pairs and
produces a scalar in [0, 1].

The ``WeightedMeanAggregator`` also supports **game-phase-aware weight
modulation**: the base weights can be scaled per-phase (opening,
middlegame, endgame) so that different signals become more or less
influential depending on the stage of the game.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import numpy as np


class Aggregator(ABC):
    """Abstract base class for signal aggregation."""

    name: str

    @abstractmethod
    def aggregate(
        self,
        signal_values: dict[str, float],
        *,
        piece_count: int | None = None,
    ) -> float:
        """
        Combine signal values into a single search utility in [0, 1].

        Parameters
        ----------
        signal_values : dict[str, float]
            Mapping from signal name to its value (each in [0, 1]).
        piece_count : int or None
            Total piece count on the board (2–32).  Used by phase-aware
            aggregators to modulate weights.

        Returns
        -------
        float in [0, 1]
        """
        ...


class WeightedMeanAggregator(Aggregator):
    """
    Weighted arithmetic mean with optional game-phase weight modulation.

    .. math::

        u = \\frac{\\sum_i w_i \\cdot s_i}{\\sum_i w_i}

    **Phase modulation** applies multiplicative adjustments to the base
    weights depending on the game phase (determined by piece count):

    * **Opening** (piece_count ≥ ``phase_thresholds['opening']``)
    * **Endgame** (piece_count < ``phase_thresholds['endgame']``)
    * **Middlegame** (everything in between)

    Parameters
    ----------
    weights : dict[str, float]
        Base signal weights.
    phase_modulation : dict[str, dict[str, float]]
        Per-phase multiplicative adjustments.  E.g.::

            {
                "opening":  {"entropy": 0.8, "legal_moves": 1.3},
                "endgame":  {"value_certainty": 1.5, "entropy": 1.2},
            }

        Missing phases or signals use multiplier 1.0.
    phase_thresholds : dict[str, int]
        Piece-count thresholds for phase detection.
    """

    name = "weighted_mean"

    def __init__(
        self,
        weights: dict[str, float] | None = None,
        phase_modulation: dict[str, dict[str, float]] | None = None,
        phase_thresholds: dict[str, int] | None = None,
    ):
        self.weights = weights or {}
        self.phase_modulation = phase_modulation or {}
        self.phase_thresholds = phase_thresholds or {"opening": 28, "endgame": 14}

    def _detect_phase(self, piece_count: int | None) -> str:
        """Classify the game phase based on piece count."""
        if piece_count is None:
            return "middlegame"
        if piece_count >= self.phase_thresholds.get("opening", 28):
            return "opening"
        if piece_count < self.phase_thresholds.get("endgame", 14):
            return "endgame"
        return "middlegame"

    def _get_modulated_weights(self, phase: str) -> dict[str, float]:
        """Apply phase modulation to base weights."""
        modulated = dict(self.weights)
        mods = self.phase_modulation.get(phase, {})
        for signal_name, multiplier in mods.items():
            if signal_name in modulated:
                modulated[signal_name] *= multiplier
        return modulated

    def aggregate(self, signal_values, *, piece_count=None) -> float:
        if not signal_values:
            return 0.0

        phase = self._detect_phase(piece_count)
        weights = self._get_modulated_weights(phase)


        numerator = 0.0
        denominator = 0.0
        for name, value in signal_values.items():
            w = weights.get(name, 1.0)
            numerator += w * value
            denominator += w

        if denominator < 1e-12:
            return 0.0
        return float(np.clip(numerator / denominator, 0.0, 1.0))


class MaxAggregator(Aggregator):
    """
    Maximum of all signal values — conservative, driven by the most
    uncertain signal.

    Useful when you want to ensure that *any* signal indicating
    high search utility triggers a large budget.
    """

    name = "max"

    def aggregate(self, signal_values, *, piece_count=None) -> float:
        if not signal_values:
            return 0.0
        return float(np.clip(max(signal_values.values()), 0.0, 1.0))


class MeanAggregator(Aggregator):
    """
    Simple arithmetic mean — equal weight to all signals.
    """

    name = "mean"

    def aggregate(self, signal_values, *, piece_count=None) -> float:
        if not signal_values:
            return 0.0
        return float(np.clip(
            sum(signal_values.values()) / len(signal_values), 0.0, 1.0
        ))


class GeometricMeanAggregator(Aggregator):
    """
    Geometric mean — penalises when any single signal is near zero.

    .. math::

        u = \\left(\\prod_i s_i\\right)^{1/n}

    If any signal is exactly 0, the geometric mean is 0 — a strong
    signal that search is unnecessary.

    To avoid numerical issues with zero-valued signals, a small epsilon
    is added before computing the product.

    Parameters
    ----------
    epsilon : float
        Small constant added to each signal to avoid log(0).
        Default: 1e-6.
    """

    name = "geometric_mean"

    def __init__(self, epsilon: float = 1e-6):
        self.epsilon = epsilon

    def aggregate(self, signal_values, *, piece_count=None) -> float:
        if not signal_values:
            return 0.0

        values = np.array(list(signal_values.values()))

        values = values + self.epsilon

        log_mean = np.mean(np.log(values))
        result = np.exp(log_mean)
        return float(np.clip(result, 0.0, 1.0))
