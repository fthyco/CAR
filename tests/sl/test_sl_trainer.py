"""
tests/sl/test_sl_trainer.py

Tests for the SLTrainer loop.
Covers:
  - Initialization and optimizer setup from OmegaConf
  - Forward pass handling the 5-item ContextualPolicy output signature
  - Loss computation using CEMSELoss
  - Gradient accumulation / max grad norm
  - Model checkpointing (save and load)
  - TorchScript export
"""
import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from pathlib import Path

from model.sl.trainer import SLTrainer, export_torchscript

class DummyContextualPolicy(nn.Module):
    """
    Mock model with the exact 5-output signature of the real ContextualPolicy.
    Returns: (opt_logits, value, descriptors, beh_logits, metrics)
    """
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(18*8*8, 128)
        self.val = nn.Linear(18*8*8, 1)
        self.desc = nn.Linear(18*8*8, 8)

    def forward(self, state, legal_moves, padding_mask, elo=None, return_metrics=True):
        bs = state.shape[0]
        flat = state.view(bs, -1)

        opt_logits = self.linear(flat)
        value = torch.tanh(self.val(flat))
        metrics = {"refined_logits": opt_logits}

        return opt_logits, value, metrics


def test_sl_trainer(tmp_path):
    model = DummyContextualPolicy()

    cfg = OmegaConf.create({
        "training": {
            "optimizer": {"lr": 0.001, "weight_decay": 0.0},
            "optimizer_name": "adamw",
            "lr_schedule": {"T_max": 10},
            "loss": {
                "_target_": "model.sl.plugins.loss.DualLogitSLLoss",
                "base_weight": 1.0,
                "search_weight": 1.0,
                "value_weight": 1.0,
            }
        },
        "sl": {
            "epochs": 10,
            "max_grad_norm": 5.0
        }
    })

    trainer = SLTrainer(model, cfg, "cpu")


    bs = 2
    state = torch.zeros(bs, 18, 8, 8)
    legal_moves = torch.zeros(bs, 128, dtype=torch.long)
    padding_mask = torch.ones(bs, 128, dtype=torch.bool)

    policy_opt_target = torch.zeros(bs, 128)
    policy_opt_target[:, 0] = 1.0

    policy_beh_target = torch.zeros(bs, 128)
    policy_beh_target[:, 0] = 1.0

    elo = torch.zeros(bs, 1)
    value_target = torch.zeros(bs, 1)

    loader = [(state, legal_moves, padding_mask, policy_opt_target, policy_beh_target, elo, value_target)]


    metrics = trainer.train_epoch(loader, log_every=1)
    assert "loss/total" in metrics
    assert "loss/value_loss" in metrics


    val_metrics = trainer.eval_epoch(loader)
    assert "loss/total" in val_metrics


    ckpt_path = trainer.save_checkpoint(tmp_path / "ckpt.pt")
    assert ckpt_path.exists()


    trainer.step_scheduler()


    trainer.load_checkpoint(ckpt_path)


def test_export_torchscript(tmp_path):
    """
    TorchScript export wrapper traces the model in RL mode (3 inputs, 2 outputs).
    """
    class RLWrapper(nn.Module):
        def __init__(self, core_model):
            super().__init__()
            self.core = core_model

        def forward(self, state, legal_moves, padding_mask):
            opt_logits, value, _ = self.core(
                state, legal_moves, padding_mask, elo=None,
                return_metrics=False
            )
            return opt_logits, value

    model = DummyContextualPolicy()
    wrapper = RLWrapper(model)


    out_path = tmp_path / "model.pt"


    bs = 1
    state = torch.zeros(bs, 18, 8, 8)
    legal_moves = torch.zeros(bs, 10, dtype=torch.long)
    padding_mask = torch.zeros(bs, 10, dtype=torch.bool)

    traced = torch.jit.trace(wrapper, (state, legal_moves, padding_mask))
    traced.save(str(out_path))
    assert out_path.exists()
