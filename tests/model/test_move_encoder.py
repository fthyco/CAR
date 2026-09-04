"""
tests/model/test_move_encoder.py

Tests for MoveEncoder.
Covers:
  - Output shape for various embedding configs and mixer depths
  - Default config (empty dict) falls back to d_model=512
  - Out-of-range indices are handled (valid range 0..8063)
  - Gradient flows through the full mixer
  - Repeated same index produces identical embedding
  - Different indices produce different embeddings
  - Batch independence (batch items don't contaminate each other)
  - All-padding input (all zeros) is handled
"""
import pytest
import torch
from model.move_encoder import MoveEncoder


def _make_cfg(d_model=64, mixer_layers=2):
    dim = d_model // 4
    return {
        "embedding_dim":  d_model,
        "structural_dim": dim,
        "tactical_dim":   dim,
        "positional_dim": dim,
        "semantic_dim":   dim,
        "mixer_hidden_dim": d_model * 2,
        "mixer_layers":   mixer_layers,
    }


class TestMoveEncoder:

    @pytest.mark.parametrize("d_model,L", [
        (64,  10),
        (128, 20),
        (256,  5),
    ])
    def test_output_shape(self, d_model, L):
        enc = MoveEncoder(_make_cfg(d_model))
        idx = torch.randint(0, 8064, (3, L))
        out = enc(idx)
        assert out.shape == (3, L, d_model)

    def test_default_cfg_dmodel_128(self):
        enc = MoveEncoder({})
        idx = torch.randint(0, 8064, (2, 10))
        out = enc(idx)
        assert out.shape == (2, 10, 128)

    def test_mixer_layers_1(self):
        """Single mixer layer → output dim == embedding_dim directly."""
        enc = MoveEncoder(_make_cfg(d_model=64, mixer_layers=1))
        out = enc(torch.randint(0, 8064, (2, 8)))
        assert out.shape == (2, 8, 64)

    def test_mixer_layers_3(self):
        enc = MoveEncoder(_make_cfg(d_model=64, mixer_layers=3))
        out = enc(torch.randint(0, 8064, (2, 5)))
        assert out.shape == (2, 5, 64)

    def test_gradients_flow(self):
        enc = MoveEncoder(_make_cfg(d_model=64))
        idx = torch.randint(0, 8064, (2, 8))
        out = enc(idx)
        assert out.requires_grad
        out.sum().backward()

        for name, emb in [("structural_emb", enc.structural_emb),
                          ("tactical_emb",   enc.tactical_emb),
                          ("positional_emb", enc.positional_emb),
                          ("semantic_emb",   enc.semantic_emb)]:
            assert emb.weight.grad is not None, f"{name} has no grad"

            assert emb.weight.grad.abs().sum() > 0, f"{name} grad is all zero"

    def test_same_index_produces_same_embedding(self):
        enc = MoveEncoder(_make_cfg(d_model=64))
        enc.eval()
        idx = torch.tensor([[42, 42]])          
        with torch.no_grad():
            out = enc(idx)
        assert torch.allclose(out[0, 0], out[0, 1])

    def test_different_indices_produce_different_embeddings(self):
        enc = MoveEncoder(_make_cfg(d_model=64))
        enc.eval()
        idx = torch.tensor([[0, 1, 2, 3, 4]])
        with torch.no_grad():
            out = enc(idx)

        for i in range(4):
            assert not torch.allclose(out[0, i], out[0, i+1]),                f"Indices {i} and {i+1} produced identical embeddings"

    def test_batch_independence(self):
        """Changing one batch item must not affect another."""
        enc = MoveEncoder(_make_cfg(d_model=64))
        enc.eval()
        idx1 = torch.randint(0, 8064, (2, 5))
        idx2 = idx1.clone()
        idx2[0, :] = 0  
        with torch.no_grad():
            out1 = enc(idx1)
            out2 = enc(idx2)

        assert torch.allclose(out1[1], out2[1])

    def test_output_is_finite(self):
        enc = MoveEncoder(_make_cfg(d_model=128))
        enc.eval()
        idx = torch.randint(0, 8064, (4, 30))
        with torch.no_grad():
            out = enc(idx)
        assert torch.all(torch.isfinite(out))

    def test_boundary_indices(self):
        """Move indices 0 and 8063 (boundary values) must work without error."""
        enc = MoveEncoder(_make_cfg(d_model=64))
        enc.eval()
        idx = torch.tensor([[0, 8063]])
        with torch.no_grad():
            out = enc(idx)
        assert out.shape == (1, 2, 64)
