"""Compose and validate evaluator outputs without model-specific branching."""
from dataclasses import dataclass
from .contracts import Evaluation, EvaluationContext, Evaluator, PolicyProvider, Position, ValueProvider


def checked_evaluation(evaluator: Evaluator, position: Position,
                       context: EvaluationContext) -> Evaluation:
    if position.terminal_value() is not None:
        raise ValueError("Terminal positions must not be evaluated by a network")
    result = evaluator.evaluate(position, context)
    return Evaluation(result.policy.aligned(position.legal_actions()), result.value)


@dataclass(frozen=True)
class ComposedEvaluator:
    policy_provider: PolicyProvider
    value_provider: ValueProvider

    @property
    def identity(self) -> str:
        return f"policy={self.policy_provider.identity};value={self.value_provider.identity}"

    def evaluate(self, position: Position, context: EvaluationContext) -> Evaluation:
        if position.terminal_value() is not None:
            raise ValueError("Terminal positions must not be evaluated by a network")
        if self.policy_provider is self.value_provider and hasattr(self.policy_provider, "evaluate"):
            result = self.policy_provider.evaluate(position, context)
        else:
            result = Evaluation(self.policy_provider.policy(position, context),
                                self.value_provider.value(position, context))
        return Evaluation(result.policy.aligned(position.legal_actions()), result.value)
