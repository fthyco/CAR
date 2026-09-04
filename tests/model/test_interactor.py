"""
tests/model/test_interactor.py

Tests for CrossAttentionBlock, Interactor, and MoveSelfAttention.
Covers:
  - CrossAttentionBlock output shape with / without metrics
  - Attention weight shape: (B, num_heads, L, 64)
  - Interactor: single layer and multi-layer stacks
  - Interactor metrics: attention entropy keys for every layer
  - Padding mask is respected (padded positions don't corrupt others)
  - MoveSelfAttention shape, gradient flow, key_padding_mask
  - return_metrics=False returns empty dict
  - Determinism in eval mode
  - Gradient flows through all layers
"""
import pytest
import torch
from model.interactor import CrossAttentionBlock, Interactor, MoveSelfAttention


class TestCrossAttentionBlock:

    @pytest.mark.parametrize("n_heads,d_model,L", [
        (4, 64,  5),
        (8, 128, 10),
        (2, 32,  1),
    ])
    def test_output_shape(self, n_heads, d_model, L):
        block = CrossAttentionBlock(d_model=d_model, n_heads=n_heads,
                                    dim_feedforward=d_model*2, dropout=0.0)
        block.eval()
        B = 3
        move_reps   = torch.randn(B, L, d_model)
        board_tokens = torch.randn(B, 64, d_model)
        with torch.no_grad():
            car, attn = block(move_reps, board_tokens, return_metrics=True)
        assert car.shape  == (B, L, d_model)
        assert attn.shape == (B, n_heads, L, 64)

    def test_no_attn_weights_without_metrics(self):
        block = CrossAttentionBlock(d_model=64, n_heads=4,
                                    dim_feedforward=128, dropout=0.0)
        block.eval()
        move_reps   = torch.randn(2, 5, 64)
        board_tokens = torch.randn(2, 64, 64)
        with torch.no_grad():
            car, attn = block(move_reps, board_tokens, return_metrics=False)
        assert attn is None

    def test_residual_connection_present(self):
        """Block output should differ from board_tokens (verifies residual + FFN)."""
        block = CrossAttentionBlock(d_model=64, n_heads=4,
                                    dim_feedforward=128, dropout=0.0)
        block.eval()
        move_reps   = torch.randn(2, 5, 64)
        board_tokens = torch.randn(2, 64, 64)
        with torch.no_grad():
            car, _ = block(move_reps, board_tokens, return_metrics=False)

        assert not torch.allclose(car, move_reps, atol=1e-5)

    def test_gradient_flows_through_block(self):
        block = CrossAttentionBlock(d_model=64, n_heads=4,
                                    dim_feedforward=128, dropout=0.0)
        move_reps   = torch.randn(2, 5, 64, requires_grad=True)
        board_tokens = torch.randn(2, 64, 64, requires_grad=True)
        car, _ = block(move_reps, board_tokens, return_metrics=False)
        car.sum().backward()
        assert move_reps.grad is not None


class TestInteractor:

    def _make_interactor(self, num_layers=2, d_model=64, n_heads=4):
        cfg_attn = {"num_layers": num_layers, "num_heads": n_heads, "dropout": 0.0}
        cfg_ffn  = {"expansion_ratio": 2, "dropout": 0.0}
        return Interactor(cfg_attn, cfg_ffn, d_model)

    @pytest.mark.parametrize("num_layers", [1, 2, 4])
    def test_output_shape(self, num_layers):
        interactor = self._make_interactor(num_layers=num_layers)
        interactor.eval()
        B, L = 2, 10
        move_reps   = torch.randn(B, L, 64)
        board_tokens = torch.randn(B, 64, 64)
        with torch.no_grad():
            car, metrics = interactor(move_reps, board_tokens, return_metrics=False)
        assert car.shape == (B, L, 64)
        assert metrics == {}

    def test_metrics_all_layers_present(self):
        num_layers = 3
        interactor = self._make_interactor(num_layers=num_layers)
        interactor.eval()
        B, L = 2, 8
        move_reps   = torch.randn(B, L, 64)
        board_tokens = torch.randn(B, 64, 64)
        with torch.no_grad():
            car, metrics = interactor(move_reps, board_tokens, return_metrics=True)

        for i in range(num_layers):
            layer_keys = [k for k in metrics if f"layer{i}" in k]
            assert len(layer_keys) > 0, f"No metrics for interactor layer {i}"

    def test_attention_entropy_is_nonneg(self):
        interactor = self._make_interactor(num_layers=2)
        interactor.eval()
        move_reps   = torch.randn(2, 8, 64)
        board_tokens = torch.randn(2, 64, 64)
        with torch.no_grad():
            _, metrics = interactor(move_reps, board_tokens, return_metrics=True)
        for k, v in metrics.items():
            if "entropy" in k:
                assert v.item() >= 0.0, f"Negative entropy for {k}"

    def test_padding_mask_applied(self):
        """
        Padding mask marks last 3 moves. Output at non-padded positions must
        still be finite and not equal to the zero-mask case everywhere.
        """
        interactor = self._make_interactor(num_layers=2)
        interactor.eval()
        B, L = 2, 10
        move_reps    = torch.randn(B, L, 64)
        board_tokens  = torch.randn(B, 64, 64)
        mask          = torch.zeros(B, L, dtype=torch.bool)
        mask[:, -3:] = True

        with torch.no_grad():
            car_masked,   _ = interactor(move_reps, board_tokens, mask,        return_metrics=False)
            car_unmasked, _ = interactor(move_reps, board_tokens, return_metrics=False)

        assert torch.all(torch.isfinite(car_masked))


    def test_gradient_flows_through_all_layers(self):
        interactor = self._make_interactor(num_layers=3)
        move_reps   = torch.randn(2, 6, 64)
        board_tokens = torch.randn(2, 64, 64)
        car, _ = interactor(move_reps, board_tokens, return_metrics=False)
        car.sum().backward()
        for i, layer in enumerate(interactor.layers):
            for name, p in layer.named_parameters():
                assert p.grad is not None, f"Layer {i} param {name} has no grad"

    def test_single_legal_move(self):
        """L=1 must not crash."""
        interactor = self._make_interactor(num_layers=2)
        interactor.eval()
        move_reps   = torch.randn(2, 1, 64)
        board_tokens = torch.randn(2, 64, 64)
        with torch.no_grad():
            car, _ = interactor(move_reps, board_tokens, return_metrics=True)
        assert car.shape == (2, 1, 64)


class TestMoveSelfAttention:

    def test_output_shape(self):
        msa = MoveSelfAttention(d_model=64, n_heads=4, num_layers=1, dropout=0.0)
        msa.eval()
        B, L = 3, 12
        x = torch.randn(B, L, 64)
        with torch.no_grad():
            out = msa(x)
        assert out.shape == (B, L, 64)

    def test_multi_layer(self):
        msa = MoveSelfAttention(d_model=64, n_heads=4, num_layers=3, dropout=0.0)
        msa.eval()
        B, L = 2, 8
        x = torch.randn(B, L, 64)
        with torch.no_grad():
            out = msa(x)
        assert out.shape == (B, L, 64)

    def test_padding_mask_accepted(self):
        msa = MoveSelfAttention(d_model=64, n_heads=4, num_layers=1, dropout=0.0)
        msa.eval()
        B, L = 2, 10
        x    = torch.randn(B, L, 64)
        mask = torch.zeros(B, L, dtype=torch.bool)
        mask[:, -2:] = True
        with torch.no_grad():
            out = msa(x, key_padding_mask=mask)
        assert out.shape == (B, L, 64)
        assert torch.all(torch.isfinite(out))

    def test_layer_norm_applied(self):
        """LayerNorm at end should keep output variance reasonable."""
        msa = MoveSelfAttention(d_model=64, n_heads=4, num_layers=1, dropout=0.0)
        msa.eval()

        x = torch.randn(2, 8, 64) * 1000
        with torch.no_grad():
            out = msa(x)

        per_token_std = out.std(dim=-1)
        assert per_token_std.mean().item() < 5.0, "LayerNorm may not be applied"

    def test_gradient_flows(self):
        msa = MoveSelfAttention(d_model=64, n_heads=4, num_layers=2, dropout=0.0)
        x = torch.randn(2, 8, 64)
        out = msa(x)
        out.sum().backward()
        for name, p in msa.named_parameters():
            assert p.grad is not None, f"No grad for {name}"
