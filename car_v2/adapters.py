"""Explicit native model adapters; training tensors and inference share one codec."""
from dataclasses import dataclass
import torch
from .contracts import Evaluation, EvaluationContext, Policy, Position
from .encoding import CARBatch, CARCodec


def evaluate_row(logits, value, actions):
    if logits.ndim != 1 or logits.numel() < len(actions):
        raise ValueError("Invalid legal logits shape")
    legal = logits[:len(actions)]
    if not torch.isfinite(legal).all():
        raise ValueError("Nonfinite legal logits")
    if value.numel() != 1:
        raise ValueError("Value must be scalar")
    return Evaluation(Policy(actions, tuple(legal.softmax(0).cpu().tolist())),
                      float(value.item()))


@dataclass
class CARAdapter:
    model: torch.nn.Module
    identity: str
    codec: CARCodec
    device: str = "cpu"

    def __post_init__(self):
        if not self.identity:
            raise ValueError("Model identity required")

    def encode_batch(self, positions, context):
        batch = self.codec.encode(positions, context, self.device)
        return batch, batch.actions

    def forward_batch(self, batch: CARBatch):
        logits, value, _ = self.model(
            batch.board, batch.move_ids, batch.padding,
            elo=batch.elo, search_budget=batch.budget, return_metrics=False)
        if logits.shape != batch.move_ids.shape or value.shape != (len(batch.actions), 1):
            raise ValueError("Model output violates CAR contract")
        return logits, value

    @torch.inference_mode()
    def evaluate(self, position: Position, context: EvaluationContext):
        if self.model.training:
            raise ValueError("Inference requires eval mode")
        if position.terminal_value() is not None:
            raise ValueError("Terminal position")
        if context.intervention_id != "none":
            raise ValueError("Interventions require an explicit evaluator")
        batch = self.codec.encode((position,), context, self.device)
        logits, value = self.forward_batch(batch)
        return evaluate_row(logits[0], value[0], batch.actions[0])

    def policy(self, position, context):
        return self.evaluate(position, context).policy

    def value(self, position, context):
        return self.evaluate(position, context).value
