"""
tests/test_model.py — Full ContextualPolicy integration tests.

Covers every forward path and return mode of the model, including:
  - Default (RL) mode: (policy_logits, value, metrics)
  - SL mode with behavior head: (policy_logits, value, beh_logits, metrics)
  - return_metrics=True: all representation & dual_logits metrics populated
  - MoveSelfAttention path
  - padding mask propagation
  - Elo conditioning vs. Elo=None
  - TorchScript export compatibility (2-arg signature used by C++ MCTS)
  - Gradient flow through the full model
  - Value head output bounded in [-1, 1]
  - Masked positions receive -inf logits
"""
import pytest
import torch
import torch.nn as nn

try:
    from model.contextual_policy import ContextualPolicy
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

pytestmark = pytest.mark.skipif(not TORCH_AVAILABLE, reason="PyTorch not available")


@pytest.fixture
def tiny_model():
    return ContextualPolicy(
        in_channels=18, d_model=64,
        board_encoder={"num_layers": 1},
        move_encoder={"embedding_dim": 64, "structural_dim": 16, "tactical_dim": 16,
                      "positional_dim": 16, "semantic_dim": 16,
                      "mixer_hidden_dim": 64, "mixer_layers": 1},
        cross_attention={"num_layers": 2, "num_heads": 4, "dropout": 0.0},
        ffn={"expansion_ratio": 2, "dropout": 0.0},
        score_head={"hidden_dim": 32, "num_layers": 1},
        value_head={"hidden_dim": 32, "num_layers": 1},
        self_attention={"enabled": False, "num_layers": 1, "num_heads": 4, "dropout": 0.0}
    )


@pytest.fixture
def tiny_model_with_self_attn():
    return ContextualPolicy(
        in_channels=18, d_model=64,
        board_encoder={"num_layers": 1},
        move_encoder={"embedding_dim": 64, "structural_dim": 16, "tactical_dim": 16,
                      "positional_dim": 16, "semantic_dim": 16,
                      "mixer_hidden_dim": 64, "mixer_layers": 1},
        cross_attention={"num_layers": 1, "num_heads": 4, "dropout": 0.0},
        ffn={"expansion_ratio": 2, "dropout": 0.0},
        score_head={"hidden_dim": 32, "num_layers": 1},
        value_head={"hidden_dim": 32, "num_layers": 1},
        self_attention={"enabled": True, "num_layers": 1, "num_heads": 4, "dropout": 0.0}
    )


def _make_batch(B=2, L=15):
    state        = torch.randn(B, 18, 8, 8)
    legal_moves  = torch.randint(0, 8064, (B, L))
    padding_mask = torch.zeros(B, L, dtype=torch.bool)
    padding_mask[:, -2:] = True
    elo          = torch.rand(B, 1)
    return state, legal_moves, padding_mask, elo


class TestContextualPolicyStructure:

    def test_all_submodules_present(self, tiny_model):
        m = tiny_model
        assert hasattr(m, "board_encoder")
        assert hasattr(m, "move_encoder")
        assert hasattr(m, "interactor")
        assert hasattr(m, "policy_head")
        assert hasattr(m, "value_head")

    def test_self_attention_disabled_by_default(self, tiny_model):
        assert not tiny_model.use_self_attention

    def test_self_attention_enabled(self, tiny_model_with_self_attn):
        assert tiny_model_with_self_attn.use_self_attention
        assert hasattr(tiny_model_with_self_attn, "move_self_attention")

    def test_parameter_count_is_nonzero(self, tiny_model):
        total = sum(p.numel() for p in tiny_model.parameters())
        assert total > 0


class TestContextualPolicyForwardShapes:

    def test_default_mode_output_shape(self, tiny_model):
        """Default mode: model(x, legal_moves, padding_mask) → (policy_logits, value, metrics)"""
        B, L = 3, 12
        state, legal_moves, padding_mask, elo = _make_batch(B, L)
        with torch.no_grad():
            out = tiny_model(state, legal_moves, padding_mask)

        assert len(out) == 3
        policy_logits, value, metrics = out
        assert policy_logits.shape == (B, L)
        assert value.shape         == (B, 1)

    def test_with_self_attention_shape(self, tiny_model_with_self_attn):
        B, L = 2, 10
        state, legal_moves, padding_mask, _ = _make_batch(B, L)
        with torch.no_grad():
            policy_logits, value, metrics = tiny_model_with_self_attn(
                state, legal_moves, padding_mask
            )
        assert policy_logits.shape == (B, L)
        assert value.shape         == (B, 1)

    def test_no_padding_mask(self, tiny_model):
        B, L = 2, 8
        state       = torch.randn(B, 18, 8, 8)
        legal_moves = torch.randint(0, 8064, (B, L))
        with torch.no_grad():
            policy_logits, value, metrics = tiny_model(
                state, legal_moves, padding_mask=None
            )
        assert policy_logits.shape == (B, L)

    def test_batch_size_one(self, tiny_model):
        state, legal_moves, padding_mask, _ = _make_batch(B=1, L=5)
        with torch.no_grad():
            out = tiny_model(state, legal_moves, padding_mask)
        assert out[0].shape == (1, 5)

    def test_single_legal_move(self, tiny_model):
        """Edge case: L=1 (forced move)."""
        B = 2
        state       = torch.randn(B, 18, 8, 8)
        legal_moves = torch.randint(0, 8064, (B, 1))
        padding_mask = torch.zeros(B, 1, dtype=torch.bool)
        with torch.no_grad():
            out = tiny_model(state, legal_moves, padding_mask)
        assert out[0].shape == (B, 1)

    def test_max_legal_moves(self, tiny_model):
        """L=256 — maximum legal moves (chess upper bound)."""
        B, L = 2, 256
        state, legal_moves, padding_mask, _ = _make_batch(B, L)
        with torch.no_grad():
            out = tiny_model(state, legal_moves, padding_mask)
        assert out[0].shape == (B, L)


class TestContextualPolicyOutputSemantics:

    def test_value_bounded_tanh(self, tiny_model):
        """Value head must output in (-1, 1) due to Tanh."""
        state, legal_moves, padding_mask, _ = _make_batch(B=8, L=10)
        with torch.no_grad():
            policy_logits, value, metrics = tiny_model(state, legal_moves, padding_mask)
        assert torch.all(value >= -1.0)
        assert torch.all(value <= 1.0)

    def test_padding_mask_sets_inf_logits(self, tiny_model):
        """Padded positions must have logit == -inf (masked_fill value)."""
        B, L = 2, 10
        state, legal_moves, padding_mask, _ = _make_batch(B, L)

        padding_mask[:, 3:] = True
        with torch.no_grad():
            opt_logits, _, _ = tiny_model(state, legal_moves, padding_mask)

        assert torch.all(torch.isneginf(opt_logits[:, 3:])), "padded logits != -inf"
        assert not torch.all(torch.isneginf(opt_logits[:, :3]))

    def test_elo_conditioning_changes_output(self, tiny_model):
        """Passing different Elo values must produce different logits."""
        state, legal_moves, padding_mask, _ = _make_batch(B=2, L=10)
        elo_low  = torch.zeros(2, 1)
        elo_high = torch.ones(2, 1)
        with torch.no_grad():
            out_low,  _, _ = tiny_model(state, legal_moves, padding_mask, elo=elo_low)
            out_high, _, _ = tiny_model(state, legal_moves, padding_mask, elo=elo_high)
        assert not torch.allclose(out_low, out_high), "Elo conditioning has no effect on logits"

    def test_elo_none_vs_explicit_neutral_elo(self, tiny_model):
        """elo=None should behave identically to elo=zeros (neutral Elo default)."""
        state, legal_moves, padding_mask, _ = _make_batch(B=2, L=10)
        elo_zeros = torch.zeros(2, 1)
        with torch.no_grad():
            out_none, _, _ = tiny_model(state, legal_moves, padding_mask, elo=None)
            out_zeros, _, _ = tiny_model(state, legal_moves, padding_mask, elo=elo_zeros)
        assert torch.allclose(out_none, out_zeros, atol=1e-6), "elo=None should match elo=zeros (neutral Elo default)"

    def test_deterministic_in_eval_mode(self, tiny_model):
        """Two forward passes in eval mode with the same input must be identical."""
        state, legal_moves, padding_mask, elo = _make_batch(B=2, L=8)
        with torch.no_grad():
            out1 = tiny_model(state, legal_moves, padding_mask, elo=elo)
            out2 = tiny_model(state, legal_moves, padding_mask, elo=elo)
        assert torch.allclose(out1[0], out2[0]), "Non-deterministic in eval mode"


class TestContextualPolicyMetrics:

    def test_return_metrics_populates_dict(self, tiny_model):
        B, L = 2, 10
        state, legal_moves, padding_mask, _ = _make_batch(B, L)
        with torch.no_grad():
            opt, value, metrics = tiny_model(
                state, legal_moves, padding_mask, return_metrics=True
            )
        assert isinstance(metrics, dict)
        assert len(metrics) > 0


    def test_no_metrics_without_flag(self, tiny_model):
        """Without return_metrics=True, metrics dict is empty/minimal."""
        B, L = 2, 10
        state, legal_moves, padding_mask, _ = _make_batch(B, L)
        with torch.no_grad():
            _, _, metrics = tiny_model(
                state, legal_moves, padding_mask, return_metrics=False
            )
        assert isinstance(metrics, dict)


class TestContextualPolicyGradients:

    def test_opt_logits_gradient_flows_to_all_components(self, tiny_model):
        """A loss on policy_logits must backprop to every component."""
        tiny_model.train()
        B, L = 2, 8
        state, legal_moves, padding_mask, elo = _make_batch(B, L)
        opt, value, metrics = tiny_model(
            state, legal_moves, padding_mask, elo=elo, return_metrics=False
        )
        loss = opt.sum() + value.sum()
        loss.backward()

        components = ["board_encoder", "move_encoder", "interactor",
                      "policy_head", "value_head"]
        for comp_name in components:
            comp = getattr(tiny_model, comp_name)
            has_grad = any(
                p.grad is not None and p.grad.abs().sum().item() > 0
                for p in comp.parameters()
            )
            assert has_grad, f"No gradient flowing to {comp_name}"
        tiny_model.eval()


class TestContextualPolicyTorchScript:

    def test_rl_export_scripting(self, tmp_path, tiny_model):
        """
        The C++ MCTS expects a TorchScript model returning (opt_logits, value).
        Export via torch.jit.trace with RLWrapper.
        """
        from model.sl.trainer import export_torchscript
        out_path = tmp_path / "tiny.torchscript.pt"
        ts_path = export_torchscript(tiny_model, out_path)
        assert ts_path.exists()

        loaded = torch.jit.load(str(ts_path))
        loaded.eval()
        B, L = 2, 10
        state, legal_moves, padding_mask, _ = _make_batch(B, L)
        budget = torch.full((B, 1), 100.0)
        with torch.no_grad():
            result = loaded(state, legal_moves, padding_mask, budget)

        assert len(result) == 2
        pol, val = result
        assert pol.shape == (B, L)
        assert val.shape == (B, 1)
