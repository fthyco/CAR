"""Deterministic reference PUCT over the evaluator contract.

No model-specific code, caching, root noise, adaptive allocation, or hidden
conditioning. Root evaluation is not a simulation. Q is stored in each node's
side-to-move perspective. First-play urgency is explicitly zero.
This is a correctness reference, not a claim of legacy C++ numerical parity.
"""
from dataclasses import dataclass, field
from math import sqrt
from typing import Callable
from .contracts import (
    EvaluationContext, Evaluator, Position, RootEdge, SearchConfig, SearchSnapshot,
)
from .evaluation import checked_evaluation


@dataclass
class _Node:
    position: Position
    prior: float = 0.
    visits: int = 0
    value_sum: float = 0.
    children: dict[str, "_Node"] = field(default_factory=dict)
    terminal: float | None = None

    @property
    def q(self):
        return self.value_sum / self.visits if self.visits else 0.


@dataclass(frozen=True)
class SimulationEvent:
    simulation: int
    path: tuple[str, ...]
    leaf_value: float  # Leaf side-to-move perspective.
    terminal: bool
    evaluator_requests: int


@dataclass(frozen=True)
class SearchResult:
    snapshots: tuple[SearchSnapshot, ...]
    simulations_completed: int
    evaluator_requests: int
    terminal_value: float | None


def _expand(node, evaluator, context):
    result = checked_evaluation(evaluator, node.position, context)
    node.children = {
        action: _Node(node.position.play(action), prior)
        for action, prior in zip(result.policy.actions, result.policy.priors)
    }
    return result.value


def _select(parent, c_puct):
    # Negative child Q converts the estimate to the parent's perspective.
    # Sorting makes equal-score ties independent of provider order.
    scale = c_puct * sqrt(max(1, parent.visits))
    return max(sorted(parent.children), key=lambda action: (
        -parent.children[action].q
        + scale * parent.children[action].prior / (1 + parent.children[action].visits)
    ))


def _snapshot(root, completed, requests, depth):
    edges = tuple(
        RootEdge(a, child.prior, child.visits, -child.q if child.visits else None)
        for a, child in sorted(root.children.items())
    )
    if not edges:
        selected = None
    elif completed == 0:
        selected = max(edges, key=lambda e: e.prior).action
    else:
        selected = max(edges, key=lambda e: (e.visits, e.prior)).action
    return SearchSnapshot(completed, requests, selected, edges, depth)


def search(
    position: Position,
    evaluator: Evaluator,
    context: EvaluationContext,
    config: SearchConfig,
    checkpoints: tuple[int, ...] | None = None,
    observer: Callable[[SimulationEvent], None] | None = None,
) -> SearchResult:
    """Execute a single search; requested intermediate snapshots are prefixes.

    The observer receives immutable events only, and cannot mutate tree nodes.
    A terminal root returns a zero-simulation snapshot even for a larger budget;
    no fictitious visits or network evaluations are produced.
    """
    budget = config.simulations
    if checkpoints is None:
        checkpoints = (0, budget) if budget else (0,)
    if (not checkpoints or any(type(x) is not int or x < 0 or x > budget for x in checkpoints)
            or tuple(sorted(set(checkpoints))) != checkpoints):
        raise ValueError("Checkpoints must be strictly increasing integers within budget")
    root = _Node(position, terminal=position.terminal_value())
    if root.terminal is not None:
        return SearchResult((_snapshot(root, 0, 0, 0),), 0, 0, root.terminal)
    _expand(root, evaluator, context)
    requests = 1
    snapshots = []
    max_depth = 0
    if 0 in checkpoints:
        snapshots.append(_snapshot(root, 0, requests, max_depth))
    for sim in range(1, budget + 1):
        node = root
        nodes = [root]
        path = []
        while node.children:
            action = _select(node, config.c_puct)
            node = node.children[action]
            nodes.append(node)
            path.append(action)
        max_depth = max(max_depth, len(path))
        node.terminal = node.position.terminal_value()
        if node.terminal is None:
            leaf = _expand(node, evaluator, context)
            requests += 1
        else:
            leaf = node.terminal
        value = leaf
        for ancestor in reversed(nodes):
            ancestor.visits += 1
            ancestor.value_sum += value
            value = -value
        if observer is not None:
            observer(SimulationEvent(sim, tuple(path), leaf, node.terminal is not None, requests))
        if sim in checkpoints:
            snapshots.append(_snapshot(root, sim, requests, max_depth))
    return SearchResult(tuple(snapshots), budget, requests, None)
