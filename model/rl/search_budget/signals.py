"""
Budget Signals — pluggable indicators of Expected Search Utility.

Each signal computes a scalar in [0, 1] answering one aspect of:
"Will additional MCTS search change the decision?"

Higher values indicate more search is useful.
Lower values indicate the decision is already clear.

Signals are intentionally model-agnostic: they receive the *output*
of the neural network (policy distribution + value), not the model itself.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


class BudgetSignal(ABC):
    """Abstract base class for a single search-budget input signal."""

    name: str  

    @abstractmethod
    def compute(
        self,
        policy: np.ndarray,
        value: float,
        legal_mask: np.ndarray,
        **context,
    ) -> float:
        """
        Compute the signal value.

        Parameters
        ----------
        policy : np.ndarray, shape (action_size,)
            Masked and normalised policy distribution (sums to 1 over
            legal moves, 0 elsewhere).
        value : float
            Value head output in [-1, 1].
        legal_mask : np.ndarray, shape (action_size,)
            Binary mask where 1 = legal move.
        **context
            Additional context (e.g., ``move_number``, ``piece_count``,
            ``remaining_time``).  Signals may ignore irrelevant keys.

        Returns
        -------
        float in [0, 1]
            0 = search is unlikely to help.
            1 = search is very likely to change the decision.
        """
        ...


class EntropySignal(BudgetSignal):
    """
    Normalised Shannon entropy of the legal-move policy distribution.

    .. math::

        H(\\pi) = -\\sum_{a \\in \\text{legal}} \\pi(a) \\log \\pi(a)

        \\text{signal} = \\frac{H(\\pi)}{\\log k}

    where *k* = number of legal moves.

    * 0 → one dominant move (search unnecessary).
    * 1 → uniform distribution (maximum uncertainty).
    """

    name = "entropy"

    def compute(self, policy, value, legal_mask, **ctx) -> float:
        legal_probs = policy[legal_mask > 0]
        k = len(legal_probs)
        if k <= 1:
            return 0.0


        nonzero = legal_probs[legal_probs > 0]
        if len(nonzero) == 0:
            return 0.0

        entropy = -np.sum(nonzero * np.log(nonzero))
        max_entropy = np.log(k)

        if max_entropy < 1e-12:
            return 0.0
        return float(np.clip(entropy / max_entropy, 0.0, 1.0))


class ConcentrationSignal(BudgetSignal):
    """
    Inverse Herfindahl Index — effective candidate count, normalised.

    .. math::

        N_{\\text{eff}} = \\frac{1}{\\sum_a \\pi(a)^2}

        \\text{signal} = \\frac{N_{\\text{eff}} - 1}{k - 1}

    where *k* = number of legal moves.

    * 0 → single dominant candidate (all mass on one move).
    * 1 → all candidates equally strong.
    """

    name = "concentration"

    def compute(self, policy, value, legal_mask, **ctx) -> float:
        legal_probs = policy[legal_mask > 0]
        k = len(legal_probs)
        if k <= 1:
            return 0.0

        herfindahl = np.sum(legal_probs ** 2)
        if herfindahl < 1e-12:
            return 1.0

        n_eff = 1.0 / herfindahl  

        return float(np.clip((n_eff - 1.0) / (k - 1.0), 0.0, 1.0))


class ValueCertaintySignal(BudgetSignal):
    """
    How uncertain the value evaluation is.

    .. math::

        \\text{signal} = 1 - |v|

    * 0 → game is effectively decided (value near ±1).
    * 1 → evaluation is completely unclear (value near 0).

    Rationale: when the value head is highly confident about the outcome,
    the specific move choice matters less — any reasonable move leads to
    the same result.  Search effort is better spent on positions where the
    evaluation is ambiguous.
    """

    name = "value_certainty"

    def compute(self, policy, value, legal_mask, **ctx) -> float:
        return float(np.clip(1.0 - abs(value), 0.0, 1.0))


class SearchGainSignal(BudgetSignal):
    """
    Estimated probability that MCTS would change the top move.

    This is the central innovation of ASBP.  Instead of asking "is this
    position complex?", it asks "will search change the decision?".

    .. math::

        N_{\\text{eff}} = \\frac{1}{\\sum_a \\pi(a)^2}

        \\text{gain} = 1 - p_{\\text{top}}^{N_{\\text{eff}}^{\\alpha}}

    where :math:`p_{\\text{top}}` is the policy probability of the top move,
    :math:`N_{\\text{eff}}` is the effective candidate count, and
    :math:`\\alpha` is a configurable exponent (default 0.5 = √).

    Intuition:

    * Sharp policy (95% on top move) → gain ≈ 0.  MCTS will almost
      certainly confirm the policy's choice.
    * Flat policy (25% each on 4 moves) → gain ≈ 1.  MCTS is very
      likely to re-rank the candidates and pick a different top move.

    Parameters
    ----------
    exponent : float
        Exponent applied to N_eff.  Default 0.5 (square root).
        Higher values increase sensitivity to candidate count.
    """

    name = "search_gain"

    def __init__(self, exponent: float = 0.5):
        self.exponent = exponent

    def compute(self, policy, value, legal_mask, **ctx) -> float:
        legal_probs = policy[legal_mask > 0]
        k = len(legal_probs)
        if k <= 1:
            return 0.0

        p_top = float(np.max(legal_probs))
        if p_top <= 0.0:
            return 1.0
        if p_top >= 1.0:
            return 0.0

        herfindahl = np.sum(legal_probs ** 2)
        n_eff = 1.0 / max(herfindahl, 1e-12)
        exponent = n_eff ** self.exponent

        gain = 1.0 - (p_top ** exponent)
        return float(np.clip(gain, 0.0, 1.0))


class LegalMovesSignal(BudgetSignal):
    """
    Normalised size of the decision space.

    .. math::

        \\text{signal} = \\min\\!\\left(\\frac{k}{K_{\\max}},\\; 1\\right)

    where *k* = number of legal moves and :math:`K_{\\max}` is a cap
    (default 60).

    * 0 → forced move (1 legal move — no decision to make).
    * 1 → many legal moves (large decision space).

    Parameters
    ----------
    k_max : int
        Cap for normalisation.  Typical maximum legal moves in chess
        is ~218, but positions with >60 legal moves are vanishingly
        rare and usually not complex.  Default 60.
    """

    name = "legal_moves"

    def __init__(self, k_max: int = 60):
        self.k_max = k_max

    def compute(self, policy, value, legal_mask, **ctx) -> float:
        k = int(np.sum(legal_mask > 0))
        if k <= 1:
            return 0.0
        return float(np.clip((k - 1) / (self.k_max - 1), 0.0, 1.0))
