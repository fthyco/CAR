import chess
import pytest

from car_v2.contracts import Evaluation, EvaluationContext, Policy, Position, SearchConfig
from car_v2.evaluation import ComposedEvaluator, checked_evaluation


def test_history_is_preserved():
    p = Position(chess.STARTING_FEN)
    for uci in ("g1f3", "g8f6", "f3g1", "f6g8") * 2:
        p = p.play(uci)
    assert p.terminal_value() == 0.0
    assert Position(p.board().fen()).terminal_value() is None


def test_policy_alignment():
    assert Policy(("b", "a"), (.3, .7)).aligned(("a", "b")).priors == (.7, .3)


@pytest.mark.parametrize("actions,priors", [
    (("a", "a"), (.5, .5)), (("a",), (.4,)),
    (("a",), (float("nan"),)), (("a", "b"), (-.1, 1.1)),
    ((), ()), (("a", "b"), (1.,)),
])
def test_invalid_policy(actions, priors):
    with pytest.raises(ValueError):
        Policy(actions, priors)


def test_invalid_value_and_legal_coverage():
    with pytest.raises(ValueError):
        Evaluation(Policy(("a",), (1.,)), float("nan"))
    with pytest.raises(ValueError):
        Policy(("a",), (1.,)).aligned(("b",))


class Provider:
    identity = "synthetic-fixture"
    calls = 0

    def evaluate(self, position, context):
        self.calls += 1
        actions = position.legal_actions()
        return Evaluation(Policy(actions, (1 / len(actions),) * len(actions)), .25)

    def policy(self, position, context):
        return self.evaluate(position, context).policy

    def value(self, position, context):
        return self.evaluate(position, context).value


def test_shared_provider_single_call_and_fixed_conditioning():
    provider = Provider()
    evaluator = ComposedEvaluator(provider, provider)
    p = Position(chess.STARTING_FEN)
    ctx = EvaluationContext(conditioning_budget=100)
    assert SearchConfig(25).simulations != SearchConfig(400).simulations
    result = checked_evaluation(evaluator, p, ctx)
    assert result.value == .25
    assert provider.calls == 1
    assert ctx.conditioning_budget == 100


def test_terminal_rejects_neural_evaluation():
    provider = Provider()
    p = Position("7k/6Q1/5K2/8/8/8/8/8 b - - 0 1")
    assert p.terminal_value() == -1.0
    with pytest.raises(ValueError):
        checked_evaluation(provider, p, EvaluationContext())
    assert provider.calls == 0
