"""Immutable, model-independent contracts. Native tensor encoding belongs in adapters."""
from dataclasses import dataclass
from math import isfinite, isclose
from typing import Protocol
import chess


@dataclass(frozen=True)
class Position:
    """A starting FEN plus the full subsequent UCI history, not just the final FEN."""
    initial_fen: str
    moves: tuple[str, ...] = ()

    def board(self) -> chess.Board:
        board = chess.Board(self.initial_fen)
        if not board.is_valid():
            raise ValueError("Invalid starting position")
        for uci in self.moves:
            board.push_uci(uci)
        return board

    def play(self, uci: str) -> "Position":
        board = self.board()
        board.push_uci(uci)
        return Position(self.initial_fen, (*self.moves, uci))

    def legal_actions(self) -> tuple[str, ...]:
        return tuple(sorted(move.uci() for move in self.board().legal_moves))

    def terminal_value(self) -> float | None:
        # Explicit experimental convention: automatic claim of available draws.
        board = self.board()
        outcome = board.outcome(claim_draw=True)
        if outcome is None:
            return None
        if outcome.winner is None:
            return 0.0
        return 1.0 if outcome.winner == board.turn else -1.0


@dataclass(frozen=True)
class EvaluationContext:
    conditioning_budget: int = 100
    self_elo: int = 1600
    opponent_elo: int = 1600
    intervention_id: str = "none"

    def __post_init__(self):
        if self.conditioning_budget < 0 or self.self_elo < 0 or self.opponent_elo < 0:
            raise ValueError("Invalid conditioning")
        if not self.intervention_id:
            raise ValueError("Empty intervention identity")


@dataclass(frozen=True)
class Policy:
    actions: tuple[str, ...]
    priors: tuple[float, ...]

    def __post_init__(self):
        if not self.actions or len(self.actions) != len(self.priors):
            raise ValueError("Invalid policy shape")
        if len(set(self.actions)) != len(self.actions):
            raise ValueError("Duplicate actions")
        if any(not isfinite(p) or p < 0 for p in self.priors):
            raise ValueError("Invalid priors")
        if not isclose(sum(self.priors), 1.0, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError("Priors must sum to one")

    def aligned(self, actions: tuple[str, ...]) -> "Policy":
        if len(actions) != len(self.actions) or set(actions) != set(self.actions):
            raise ValueError("Policy must cover exactly the legal actions")
        lookup = dict(zip(self.actions, self.priors))
        return Policy(actions, tuple(lookup[a] for a in actions))


@dataclass(frozen=True)
class Evaluation:
    policy: Policy
    value: float

    def __post_init__(self):
        if not isfinite(self.value) or not -1.0 <= self.value <= 1.0:
            raise ValueError("Value must be finite and in [-1, 1], side to move")


class Evaluator(Protocol):
    identity: str

    def evaluate(self, position: Position, context: EvaluationContext) -> Evaluation:
        ...


class PolicyProvider(Protocol):
    identity: str

    def policy(self, position: Position, context: EvaluationContext) -> Policy:
        ...


class ValueProvider(Protocol):
    identity: str

    def value(self, position: Position, context: EvaluationContext) -> float:
        ...


@dataclass(frozen=True)
class SearchConfig:
    simulations: int
    c_puct: float = 1.25

    def __post_init__(self):
        if self.simulations < 0 or not isfinite(self.c_puct) or self.c_puct < 0:
            raise ValueError("Invalid search configuration")


@dataclass(frozen=True)
class RootEdge:
    action: str
    prior: float
    visits: int
    q: float | None  # Root player's perspective; None if unvisited.


@dataclass(frozen=True)
class SearchSnapshot:
    simulations: int
    evaluator_requests: int  # Joint evaluation requests, not actual model forwards.
    selected_action: str | None
    edges: tuple[RootEdge, ...]
    max_depth: int
