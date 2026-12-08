import chess
import pytest
from car_v2.contracts import Evaluation, EvaluationContext, Policy, Position, SearchConfig
from car_v2.search import search


class Uniform:
    identity = "uniform"
    def __init__(self, value=0.):
        self.v = value
        self.calls = []
    def evaluate(self, position, context):
        self.calls.append((position, context))
        actions = position.legal_actions()
        return Evaluation(Policy(actions, (1/len(actions),)*len(actions)), self.v)


def test_prefix_and_budget_isolation():
    p = Position(chess.STARTING_FEN)
    ctx = EvaluationContext(conditioning_budget=100)
    long = Uniform()
    result = search(p, long, ctx, SearchConfig(32), (0, 8, 32))
    short = Uniform()
    prefix = search(p, short, ctx, SearchConfig(8))
    assert result.snapshots[:2] == prefix.snapshots
    assert long.calls[:len(short.calls)] == short.calls
    assert all(c == ctx for _, c in long.calls)
    for s in result.snapshots:
        assert sum(e.visits for e in s.edges) == s.simulations
        assert s.selected_action in p.legal_actions()
        assert s.evaluator_requests <= s.simulations + 1
    assert result.evaluator_requests == len(long.calls)


def test_observation_does_not_change_result():
    p = Position(chess.STARTING_FEN)
    c = EvaluationContext()
    events = []
    a = search(p, Uniform(), c, SearchConfig(12), observer=events.append)
    b = search(p, Uniform(), c, SearchConfig(12))
    assert a == b
    assert len(events) == 12
    assert events[-1].evaluator_requests == a.evaluator_requests


def test_leaf_value_perspective():
    p = Position(chess.STARTING_FEN)
    r = search(p, Uniform(.75), EvaluationContext(), SearchConfig(1))
    visited = [e for e in r.snapshots[-1].edges if e.visits]
    assert len(visited) == 1 and visited[0].q == -.75
    assert r.evaluator_requests == 2


def test_mate_is_not_evaluated():
    p = Position("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
    mate = next(a for a in p.legal_actions() if p.play(a).board().is_checkmate())
    class MatePrior(Uniform):
        def evaluate(self, position, context):
            self.calls.append((position, context))
            actions = position.legal_actions()
            return Evaluation(Policy(actions, tuple(float(a == mate) for a in actions)), 0.)
    evaluator = MatePrior()
    events = []
    r = search(p, evaluator, EvaluationContext(), SearchConfig(3), observer=events.append)
    assert r.snapshots[-1].selected_action == mate
    assert next(e for e in r.snapshots[-1].edges if e.action == mate).q == 1.
    assert r.evaluator_requests == 1
    assert all(e.terminal and e.leaf_value == -1. for e in events)


def test_terminal_root():
    p = Position("7k/6Q1/5K2/8/8/8/8/8 b - - 0 1")
    evaluator = Uniform()
    r = search(p, evaluator, EvaluationContext(), SearchConfig(10))
    assert r.terminal_value == -1.
    assert r.simulations_completed == r.evaluator_requests == 0
    assert r.snapshots[0].selected_action is None


@pytest.mark.parametrize("schedule", [(2,1), (0,0), (-1,), (9,), ()])
def test_bad_schedule(schedule):
    with pytest.raises(ValueError):
        search(Position(chess.STARTING_FEN), Uniform(), EvaluationContext(), SearchConfig(8), schedule)


def test_provider_order_and_ties():
    p = Position(chess.STARTING_FEN)
    class Reverse(Uniform):
        def evaluate(self, position, context):
            r = super().evaluate(position, context)
            return Evaluation(Policy(tuple(reversed(r.policy.actions)),
                                     tuple(reversed(r.policy.priors))), r.value)
    assert search(p, Uniform(), EvaluationContext(), SearchConfig(10)) == search(p, Reverse(), EvaluationContext(), SearchConfig(10))
