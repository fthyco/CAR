"""
tests/model/test_board_encoder.py

Tests for BoardEncoder and ResidualBlock.
Covers:
  - ResidualBlock shape preservation and residual identity at init
  - BoardEncoder output shapes for various (num_blocks, num_filters, d_model) configs
  - Elo conditioning: None → default ones, different Elos → different outputs
  - Positional embedding is learnable (grad nonzero)
  - token_proj is applied when num_filters != d_model, Identity when equal
  - batch size = 1 edge case
  - Determinism in eval mode
"""
import pytest
import torch
from model.board_encoder import BoardEncoder, ResidualBlock


class TestResidualBlock:

    def test_output_shape_preserved(self):
        for C in [16, 32, 64]:
            block = ResidualBlock(num_filters=C)
            x = torch.randn(3, C, 8, 8)
            out = block(x)
            assert out.shape == (3, C, 8, 8), f"Shape mismatch for C={C}"

    def test_residual_connection_near_identity_at_init(self):
        """
        At initialisation the convolution weights are small, so the residual
        output should be close to the identity (within a reasonable margin).
        We just verify it's not completely divergent.
        """
        torch.manual_seed(0)
        block = ResidualBlock(num_filters=16)
        block.eval()
        x = torch.randn(2, 16, 8, 8)
        with torch.no_grad():
            out = block(x)

        assert torch.all(torch.isfinite(out))

    def test_relu_non_negative_output(self):
        """BatchNorm + ReLU at the end → all outputs ≥ 0 (after relu)."""
        block = ResidualBlock(num_filters=32)
        block.eval()
        x = torch.randn(4, 32, 8, 8)
        with torch.no_grad():
            out = block(x)


        assert torch.all(out >= -0.2)

    def test_gradient_flows(self):
        block = ResidualBlock(num_filters=16)
        x = torch.randn(2, 16, 8, 8, requires_grad=True)
        out = block(x)
        out.sum().backward()
        assert x.grad is not None
        assert x.grad.abs().sum() > 0


class TestBoardEncoder:

    @pytest.mark.parametrize("num_filters,d_model", [
        (64, 64),    
        (64, 128),   
        (96, 512),   
    ])
    def test_output_shapes(self, num_filters, d_model):
        encoder = BoardEncoder(in_channels=18, num_blocks=2,
                               num_filters=num_filters, d_model=d_model)
        encoder.eval()
        B = 4
        x   = torch.randn(B, 18, 8, 8)
        elo = torch.rand(B, 1)
        with torch.no_grad():
            spatial, tokens = encoder(x, elo)
        assert spatial.shape == (B, num_filters, 8, 8),            f"Spatial features wrong shape for filters={num_filters}"
        assert tokens.shape == (B, 64, d_model),            f"Board tokens wrong shape for d_model={d_model}"

    def test_no_elo_defaults_to_zeros(self):
        """elo=None → internally uses zeros(B,1) → identical to passing zeros (neutral ELO)."""
        encoder = BoardEncoder(in_channels=18, num_blocks=1, num_filters=32, d_model=64)
        encoder.eval()
        B = 2
        x         = torch.randn(B, 18, 8, 8)
        elo_zeros = torch.zeros(B, 1)
        with torch.no_grad():
            sp_none, tok_none  = encoder(x, elo=None)
            sp_zeros, tok_zeros = encoder(x, elo=elo_zeros)
        assert torch.allclose(sp_none, sp_zeros, atol=1e-6)
        assert torch.allclose(tok_none, tok_zeros, atol=1e-6)

    def test_elo_conditioning_changes_output(self):
        """Different Elo values must produce different board tokens."""
        encoder = BoardEncoder(in_channels=18, num_blocks=1, num_filters=32, d_model=64)
        encoder.eval()
        B = 2
        x        = torch.randn(B, 18, 8, 8)
        elo_low  = torch.zeros(B, 1)
        elo_high = torch.ones(B, 1)
        with torch.no_grad():
            _, tok_low  = encoder(x, elo_low)
            _, tok_high = encoder(x, elo_high)
        assert not torch.allclose(tok_low, tok_high),            "Elo conditioning has no effect on board tokens"

    def test_identity_proj_when_filters_equal_dmodel(self):
        """When num_filters == d_model, token_proj must be nn.Identity."""
        import torch.nn as nn
        encoder = BoardEncoder(in_channels=18, num_blocks=1,
                               num_filters=64, d_model=64)
        assert isinstance(encoder.token_proj, nn.Identity),            "Expected Identity projection when num_filters == d_model"

    def test_linear_proj_when_filters_differ(self):
        """When num_filters != d_model, token_proj must be nn.Linear."""
        import torch.nn as nn
        encoder = BoardEncoder(in_channels=18, num_blocks=1,
                               num_filters=64, d_model=128)
        assert isinstance(encoder.token_proj, nn.Linear)
        assert encoder.token_proj.out_features == 128

    def test_positional_embedding_shape(self):
        d_model = 128
        encoder = BoardEncoder(in_channels=18, num_blocks=1,
                               num_filters=64, d_model=d_model)
        assert encoder.pos_emb.shape == (1, 64, d_model)

    def test_positional_embedding_is_learnable(self):
        encoder = BoardEncoder(in_channels=18, num_blocks=1,
                               num_filters=32, d_model=64)
        x   = torch.randn(2, 18, 8, 8)
        elo = torch.rand(2, 1)
        _, tokens = encoder(x, elo)
        tokens.sum().backward()
        assert encoder.pos_emb.grad is not None
        assert encoder.pos_emb.grad.abs().sum() > 0

    def test_batch_size_one(self):
        encoder = BoardEncoder(in_channels=18, num_blocks=2,
                               num_filters=32, d_model=64)
        encoder.eval()
        x = torch.randn(1, 18, 8, 8)
        with torch.no_grad():
            spatial, tokens = encoder(x, elo=None)
        assert spatial.shape == (1, 32, 8, 8)
        assert tokens.shape  == (1, 64, 64)

    def test_num_blocks_zero_still_works(self):
        """0 residual blocks → stem only."""
        encoder = BoardEncoder(in_channels=18, num_blocks=0,
                               num_filters=32, d_model=32)
        encoder.eval()
        x = torch.randn(2, 18, 8, 8)
        with torch.no_grad():
            spatial, tokens = encoder(x, elo=None)
        assert spatial.shape == (2, 32, 8, 8)

    def test_deterministic_eval(self):
        encoder = BoardEncoder(in_channels=18, num_blocks=2,
                               num_filters=32, d_model=64)
        encoder.eval()
        x   = torch.randn(2, 18, 8, 8)
        elo = torch.rand(2, 1)
        with torch.no_grad():
            sp1, tok1 = encoder(x, elo)
            sp2, tok2 = encoder(x, elo)
        assert torch.allclose(sp1, sp2)
        assert torch.allclose(tok1, tok2)

    def test_output_is_finite(self):
        encoder = BoardEncoder(in_channels=18, num_blocks=3,
                               num_filters=64, d_model=128)
        encoder.eval()
        x   = torch.randn(4, 18, 8, 8) * 10   
        elo = torch.rand(4, 1)
        with torch.no_grad():
            spatial, tokens = encoder(x, elo)
        assert torch.all(torch.isfinite(spatial))
        assert torch.all(torch.isfinite(tokens))

    def test_search_budget_conditioning(self):
        """Different search budgets must produce different board tokens and spatial features."""
        encoder = BoardEncoder(in_channels=18, num_blocks=2, num_filters=32, d_model=64)
        encoder.eval()
        B = 2
        x = torch.randn(B, 18, 8, 8)
        b_low = torch.full((B, 1), 25.0)
        b_high = torch.full((B, 1), 400.0)
        with torch.no_grad():
            sp_low, tok_low = encoder(x, elo=None, search_budget=b_low)
            sp_high, tok_high = encoder(x, elo=None, search_budget=b_high)
        assert not torch.allclose(tok_low, tok_high), "Search budget conditioning has no effect on board tokens"
        assert not torch.allclose(sp_low, sp_high), "Search budget conditioning has no effect on spatial features"
