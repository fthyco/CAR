"""
Bug-reproducing tests for SL-MCTS training pipeline.

Each test targets a specific discovered bug and is designed to:
  - FAIL on the current (buggy) code
  - PASS after the corresponding fix is applied

Bugs covered:
  Bug 4: CEMSELoss entropy_bonus always zero
  Bug 5: DualLogitSLLoss entropy_weight unused
  Bug 3: SL-MCTS reads wrong dataset config
  Bug 7: Silent error swallowing (bare except)
  Bug 8: Checkpoint missing optimizer/scheduler state
"""
import pytest
import torch
from omegaconf import OmegaConf

from model.sl.plugins.loss import DualLogitSLLoss
from model.base_state import Context, Result


class TestDualLogitSLLossEntropyBug:
    """
    DualLogitSLLoss accepts entropy_weight=0.01 but never uses it in
    the total_loss computation. The entropy term is completely absent.
    """

    def _make_dual_context(self):
        """Create a context with all dual-logit fields populated."""
        B, N, D = 2, 8, 32
        z_logits = torch.randn(B, N)
        delta_logits = torch.randn(B, N, D) * 0.1
        combined = z_logits + delta_logits.sum(dim=-1)

        target = torch.softmax(torch.randn(B, N), dim=1)

        v_pred = torch.tensor([[0.0], [0.0]])
        v_target = torch.tensor([[0.0], [0.0]])

        return Context(
            state=None, model=None, step=0,
            extra={
                "refined_logits": combined,
                "policy_opt_target": target,
                "value_pred": v_pred,
                "value_target": v_target,
                "base_logits": z_logits,
                "residual": delta_logits,
                "padding_mask": None,
            }
        )

    def test_entropy_weight_changes_total_loss(self):
        """Total loss should differ when entropy_weight is large vs zero."""
        torch.manual_seed(42)
        ctx_a = self._make_dual_context()
        torch.manual_seed(42)
        ctx_b = self._make_dual_context()

        loss_no_ent = DualLogitSLLoss(entropy_weight=0.0)
        loss_with_ent = DualLogitSLLoss(entropy_weight=5.0)

        res_no = loss_no_ent.execute(ctx_a)
        res_with = loss_with_ent.execute(ctx_b)

        assert abs(res_with.value.item() - res_no.value.item()) > 0.01, (
            f"entropy_weight should affect total_loss. "
            f"Without: {res_no.value.item():.6f}, With: {res_with.value.item():.6f}"
        )
