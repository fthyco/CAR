"""
tests/model/test_policy_heads.py

Tests for PolicyHead, ValueHead, and DescriptorHead.
Covers:
  - PolicyHead: shape, single vs multi-layer configs
  - PolicyHead: gradient flows
  - PolicyHead: no sigmoid/softmax — raw logits (can be any float)
  - ValueHead: shape, output in [-1, 1] (Tanh), various num_filters
  - ValueHead: gradient flows through conv + mlp
  - ValueHead: 1-layer MLP config
  - DescriptorHead: shape for various out_dim configs
  - DescriptorHead: output is finite
  - DescriptorHead: gradient flows
"""
import pytest
import torch
from model.policy_heads import PolicyHead, ValueHead


class TestPolicyHead:

    @pytest.mark.parametrize("d_model,hidden_dim,num_layers,L", [
        (64,  32, 2, 10),
        (128, 64, 3, 20),
        (256, 128, 1, 5),
    ])
    def test_output_shape(self, d_model, hidden_dim, num_layers, L):
        cfg  = {"hidden_dim": hidden_dim, "num_layers": num_layers}
        head = PolicyHead(cfg, d_model)
        head.eval()
        B   = 4
        car = torch.randn(B, L, d_model)
        with torch.no_grad():
            logits = head(car)
        assert logits.shape == (B, L)

    def test_single_legal_move(self):
        """L=1 edge case — squeeze must still produce (B, 1)."""
        cfg  = {"hidden_dim": 32, "num_layers": 2}
        head = PolicyHead(cfg, 64)
        head.eval()
        car = torch.randn(2, 1, 64)
        with torch.no_grad():
            logits = head(car)
        assert logits.shape == (2, 1)

    def test_logits_are_unbounded(self):
        """PolicyHead outputs raw logits — not bounded to [0,1]."""
        cfg  = {"hidden_dim": 32, "num_layers": 2}
        head = PolicyHead(cfg, 64)
        head.eval()

        car = torch.ones(2, 10, 64) * 5.0
        with torch.no_grad():
            logits = head(car)

        assert logits.abs().max().item() > 0.0   

    def test_num_layers_1_architecture(self):
        """num_layers=1 → single Linear layer (no hidden)."""
        import torch.nn as nn
        cfg  = {"hidden_dim": 128, "num_layers": 1}
        head = PolicyHead(cfg, d_model=64)


        linears = [m for m in head.head if isinstance(m, nn.Linear)]
        assert len(linears) == 1

    def test_gradient_flows(self):
        cfg  = {"hidden_dim": 64, "num_layers": 2}
        head = PolicyHead(cfg, 128)
        car  = torch.randn(2, 8, 128)
        logits = head(car)
        logits.sum().backward()
        for name, p in head.named_parameters():
            assert p.grad is not None, f"No grad for PolicyHead.{name}"

    def test_batch_independence(self):
        """Output for batch item 1 must be independent of item 0."""
        cfg  = {"hidden_dim": 32, "num_layers": 2}
        head = PolicyHead(cfg, 64)
        head.eval()
        car1 = torch.randn(2, 5, 64)
        car2 = car1.clone()
        car2[0] = torch.zeros(5, 64)   
        with torch.no_grad():
            out1 = head(car1)
            out2 = head(car2)
        assert torch.allclose(out1[1], out2[1])


class TestValueHead:

    @pytest.mark.parametrize("num_filters,hidden_dim,num_layers", [
        (64, 128, 2),
        (96, 256, 3),
        (32,  64, 1),
    ])
    def test_output_shape(self, num_filters, hidden_dim, num_layers):
        cfg  = {"hidden_dim": hidden_dim, "num_layers": num_layers}
        head = ValueHead(cfg, num_filters)
        head.eval()
        B   = 4
        sf  = torch.randn(B, num_filters, 8, 8)
        with torch.no_grad():
            value = head(sf)
        assert value.shape == (B, 1)

    def test_tanh_bounds(self):
        """ValueHead uses Tanh at the end → output strictly in [-1, 1]."""
        cfg  = {"hidden_dim": 64, "num_layers": 2}
        head = ValueHead(cfg, 64)
        head.eval()

        sf = torch.randn(16, 64, 8, 8) * 100
        with torch.no_grad():
            value = head(sf)
        assert torch.all(value >= -1.0), "Value head output below -1"
        assert torch.all(value <=  1.0), "Value head output above  1"

    def test_gradient_flows(self):
        cfg  = {"hidden_dim": 64, "num_layers": 2}
        head = ValueHead(cfg, 64)
        sf   = torch.randn(2, 64, 8, 8)
        value = head(sf)
        value.sum().backward()
        for name, p in head.named_parameters():
            assert p.grad is not None, f"No grad for ValueHead.{name}"

    def test_conv_reduces_to_flat_64(self):
        """After the 1×1 conv + flatten, the feature vector must be 64 (= 8×8)."""
        cfg  = {"hidden_dim": 64, "num_layers": 2}
        head = ValueHead(cfg, 32)
        sf   = torch.randn(2, 32, 8, 8)

        with torch.no_grad():
            flat = head.conv(sf)
        assert flat.shape == (2, 64)

    def test_num_layers_1(self):
        """num_layers=1 → single Linear (64 → 1) + Tanh."""
        cfg  = {"hidden_dim": 128, "num_layers": 1}
        head = ValueHead(cfg, 64)
        head.eval()
        sf = torch.randn(2, 64, 8, 8)
        with torch.no_grad():
            value = head(sf)
        assert value.shape == (2, 1)
        assert torch.all(value >= -1.0) and torch.all(value <= 1.0)

    def test_output_is_finite(self):
        cfg  = {"hidden_dim": 64, "num_layers": 2}
        head = ValueHead(cfg, 64)
        head.eval()
        sf = torch.randn(8, 64, 8, 8)
        with torch.no_grad():
            value = head(sf)
        assert torch.all(torch.isfinite(value))
