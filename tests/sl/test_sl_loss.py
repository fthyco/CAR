import pytest
import torch
from omegaconf import OmegaConf

from model.sl.plugins.loss import SearchOrientedCARLoss, DualLogitSLLoss, SearchTrajectoryCARLoss
from model.base_state import Context, Result


def _make_ctx(
    B: int = 4,
    n_legal: int = 35,
    n_vocab: int = 80,
    seed: int = 0,
) -> tuple:
    """
    Build a Context and the padding_mask for SearchOrientedCARLoss.execute().
    Returns (ctx, padding_mask).
    Legal moves occupy positions [0, n_legal); the rest are padding.
    """
    torch.manual_seed(seed)
    padding_mask = torch.zeros(B, n_vocab, dtype=torch.bool)
    padding_mask[:, n_legal:] = True

    logits = torch.randn(B, n_vocab).masked_fill(padding_mask, -1e9)

    target = torch.zeros(B, n_vocab)
    for i in range(B):
        idx = torch.randint(n_legal, (1,)).item()
        target[i, idx] = 1.0

    ctx = Context(
        state=None, model=None, step=0,
        extra={
            "refined_logits": logits,
            "policy_opt_target": target,
            "padding_mask": padding_mask,
            "value_pred": torch.zeros(B, 1),
            "value_target": torch.zeros(B, 1),
        },
    )
    return ctx, padding_mask


class TestSearchOrientedCARLoss:
    def test_returns_result_with_scalar_loss(self):
        loss_fn = SearchOrientedCARLoss(policy_weight=1.0, value_weight=1.0, entropy_weight=0.01)
        ctx, _ = _make_ctx()
        res = loss_fn.execute(ctx)
        assert isinstance(res.value, torch.Tensor)
        assert res.value.dim() == 0
        assert res.value.item() > 0.0

    def test_metrics_dict_contains_required_keys(self):
        loss_fn = SearchOrientedCARLoss()
        ctx, _ = _make_ctx()
        loss_fn.execute(ctx)
        metrics = loss_fn.metrics()
        for key in (
            "loss/total",
            "loss/policy",
            "loss/value_loss",
            "policy/top1",
            "policy/top3",
            "policy/top5",
            "entropy/target",
            "entropy/prediction",
            "entropy/kl",
            "value/mae",
        ):
            assert key in metrics, f"Missing metric: {key}"

    def test_loss_is_differentiable(self):
        loss_fn = SearchOrientedCARLoss()
        ctx, _ = _make_ctx()
        ctx.extra["refined_logits"] = ctx.extra["refined_logits"].clone().requires_grad_(True)
        res = loss_fn.execute(ctx)
        res.value.backward()
        assert ctx.extra["refined_logits"].grad is not None

    def test_dual_logit_alias(self):
        """Verify DualLogitSLLoss is an alias to SearchOrientedCARLoss for config backward compatibility."""
        assert DualLogitSLLoss is SearchOrientedCARLoss

    def test_trajectory_credit_assignment(self):
        """Verify trajectory loss reinforces higher-quality decisions and penalizes blunders."""
        B, L, K = 2, 10, 4
        logits = torch.zeros(B, L, requires_grad=True)
        traj_moves = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.long)
        traj_qualities = torch.tensor([[-0.8, -0.2, 0.4, 0.9], [-0.8, -0.2, 0.4, 0.9]], dtype=torch.float32)

        ctx = Context(
            state=None, model=None, step=0,
            extra={
                "logits": logits,
                "traj_moves": traj_moves,
                "traj_qualities": traj_qualities,
                "value_pred": torch.zeros(B, 1),
                "value_target": torch.zeros(B, 1),
            },
        )

        loss_fn = SearchTrajectoryCARLoss(search_weight=1.0, value_weight=0.0, entropy_weight=0.0, entropy_floor_weight=0.0)
        res = loss_fn.execute(ctx)
        res.value.backward()

        assert logits.grad[0, 3].item() < logits.grad[0, 0].item()
        assert "loss/search_loss" in res.meta
        assert "search/mean_q" in res.meta
        assert "search/advantage_mean" in res.meta
        assert "search/advantage_std" in res.meta

    def test_advantage_normalization_and_clipping(self):
        """Verify advantages are z-score normalized and clipped to [-max_advantage, max_advantage]."""
        B, L, K = 4, 10, 4
        logits = torch.zeros(B, L)
        traj_moves = torch.zeros(B, K, dtype=torch.long)
        traj_qualities = torch.tensor([
            [-10.0, 0.0, 0.0, 10.0],
            [-5.0, 0.0, 0.0, 5.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 2.0, 3.0, 4.0],
        ], dtype=torch.float32)

        ctx = Context(
            state=None, model=None, step=0,
            extra={
                "logits": logits,
                "traj_moves": traj_moves,
                "traj_qualities": traj_qualities,
                "value_pred": torch.zeros(B, 1),
                "value_target": torch.zeros(B, 1),
            },
        )

        loss_fn = SearchTrajectoryCARLoss(max_advantage=2.0, baseline_type="value")
        res = loss_fn.execute(ctx)
        assert res.meta["search/mean_abs_norm_advantage"] <= 2.0
        assert res.meta["search/advantage_std"] > 0.0

    def test_adaptive_entropy_floor(self):
        """Verify adaptive entropy floor increases penalty when policy entropy collapses below target."""
        B, L = 2, 10
        low_ent_logits = torch.tensor([[100.0] + [0.0] * 9, [100.0] + [0.0] * 9])
        high_ent_logits = torch.zeros(B, L)

        loss_fn = SearchTrajectoryCARLoss(
            search_weight=0.0,
            value_weight=0.0,
            entropy_weight=0.1,
            entropy_floor_weight=0.5,
            target_entropy=2.0,
        )

        ctx_low = Context(
            state=None, model=None, step=0,
            extra={
                "logits": low_ent_logits,
                "value_pred": torch.zeros(B, 1),
                "value_target": torch.zeros(B, 1),
            },
        )
        res_low = loss_fn.execute(ctx_low)
        assert res_low.meta["entropy/gap"] > 1.5
        assert res_low.meta["entropy/floor_penalty"] > 0.5

        ctx_high = Context(
            state=None, model=None, step=0,
            extra={
                "logits": high_ent_logits,
                "value_pred": torch.zeros(B, 1),
                "value_target": torch.zeros(B, 1),
            },
        )
        res_high = loss_fn.execute(ctx_high)
        assert res_high.meta["entropy/gap"] == 0.0
        assert res_high.meta["entropy/floor_penalty"] == 0.0

    def test_log_prob_clamping(self):
        """Verify log-probabilities are floored to prevent -inf gradient spikes."""
        B, L, K = 1, 10, 1
        logits = torch.tensor([[-1000.0] + [0.0] * 9], requires_grad=True)
        traj_moves = torch.tensor([[0]], dtype=torch.long)
        traj_qualities = torch.tensor([[1.0]], dtype=torch.float32)

        ctx = Context(
            state=None, model=None, step=0,
            extra={
                "logits": logits,
                "traj_moves": traj_moves,
                "traj_qualities": traj_qualities,
                "value_pred": torch.zeros(B, 1),
                "value_target": torch.zeros(B, 1),
            },
        )

        loss_fn = SearchTrajectoryCARLoss(
            search_weight=1.0, value_weight=0.0, entropy_weight=0.0,
            entropy_floor_weight=0.0, min_log_prob=-4.6
        )
        res = loss_fn.execute(ctx)
        res.value.backward()
        assert torch.isfinite(logits.grad).all()
        assert not torch.isnan(logits.grad).any()
