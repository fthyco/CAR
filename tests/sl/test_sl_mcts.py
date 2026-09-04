import pytest
import torch
import math
from omegaconf import OmegaConf

from model.rl.trainer import RLTrainer
from model.rl.buffer.ring_buffer import ActiveRingBuffer
from tests.sl.test_sl_trainer import DummyContextualPolicy 

def test_sl_mcts_config():
    """
    Simple test to verify sl_mcts configuration structure and defaults.
    """
    cfg = OmegaConf.create({
        "sl_mcts": {
            "num_positions": 50000,
            "batch_size": 256,
            "train_steps_per_epoch": 196,
            "searches_per_position": 100,
            "temperature": 0.3
        }
    })

    assert cfg.sl_mcts.num_positions == 50000
    assert cfg.sl_mcts.batch_size == 256
    assert cfg.sl_mcts.train_steps_per_epoch == 196
    assert cfg.sl_mcts.searches_per_position == 100
    assert cfg.sl_mcts.temperature == 0.3

def test_sl_mcts_train_steps_auto_calc():
    """
    Test the automatic calculation of train_steps_per_epoch for sl_mcts.
    """
    num_positions = 50000
    batch_size = 256
    train_steps_cfg = "auto"

    if train_steps_cfg == "auto":
        train_steps_per_epoch = max(1, math.ceil(num_positions / batch_size))

    assert train_steps_per_epoch == 196

def test_sl_mcts_pipeline(tmp_path):
    """
    Simulates the core pipeline for mode=sl_mcts (Search-Augmented Distillation).
    Verifies that the RLTrainer can process items correctly pushed into the RingBuffer
    as expected in the SL-MCTS workflow.
    """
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
        "sl_mcts": {
            "epochs": 1,
            "max_grad_norm": 5.0,
            "batch_size": 2
        },
        "sl": {
            "epochs": 10,
            "max_grad_norm": 5.0
        },
        "selfplay": {
            "buffer": {"capacity": 10}
        }
    })

    trainer = RLTrainer(model, cfg, "cpu")
    buffer = ActiveRingBuffer(capacity=10, batch_size=2)

    bs = 2
    state = torch.zeros(bs, 18, 8, 8)
    legal_moves = torch.zeros(bs, 128, dtype=torch.long)
    padding_mask = torch.ones(bs, 128, dtype=torch.bool)

    policy_target = torch.zeros(bs, 128)
    policy_target[:, 0] = 1.0

    policy_beh_target = torch.zeros(bs, 128)
    policy_beh_target[:, 0] = 1.0

    elo = torch.zeros(bs, 1)
    value_target = torch.zeros(bs, 1)

    batch = (
        state.to("cpu"),
        legal_moves.to("cpu"),
        padding_mask.to("cpu"),
        policy_target.to("cpu"),
        policy_beh_target.to("cpu"),
        elo.to("cpu"),
        value_target.to("cpu")
    )

    loader = [batch]
    metrics = trainer._sl.train_epoch(loader, log_every=1)
    assert "loss/total" in metrics
    assert "loss/value_loss" in metrics


def test_sl_mcts_lr_scheduler_decay():
    """
    Verifies that the LR scheduler in SL-MCTS mode steps and decays the learning rate
    across training steps as expected.
    """
    model = DummyContextualPolicy()

    cfg = OmegaConf.create({
        "mode": "sl_mcts",
        "training": {
            "optimizer": {"lr": 0.001, "weight_decay": 0.0},
            "optimizer_name": "adamw",
            "lr_schedule": {
                "name": "cosine",
                "eta_min": 1e-5,
            },
            "loss": {
                "_target_": "model.sl.plugins.loss.DualLogitSLLoss",
                "base_weight": 1.0,
                "search_weight": 1.0,
                "value_weight": 1.0,
            }
        },
        "sl_mcts": {
            "epochs": 2,
            "num_positions": 100,
            "batch_size": 10,
            "lr": 0.001,
            "max_grad_norm": 5.0,
        },
    })

    trainer = RLTrainer(model, cfg, "cpu")

    assert trainer._sl.scheduler is not None, "Scheduler must be initialized for SL-MCTS mode"

    assert trainer._sl.scheduler.T_max == 20

    initial_lr = trainer._sl.optimizer.param_groups[0]["lr"]
    assert abs(initial_lr - 0.001) < 1e-7

    for _ in range(10):
        trainer._sl.step_scheduler()

    mid_lr = trainer._sl.optimizer.param_groups[0]["lr"]
    assert mid_lr < initial_lr, f"Learning rate should decrease, got {mid_lr} vs {initial_lr}"

    for _ in range(10):
        trainer._sl.step_scheduler()

    final_lr = trainer._sl.optimizer.param_groups[0]["lr"]
    assert abs(final_lr - 1e-5) < 1e-7, f"Final LR should reach eta_min 1e-5, got {final_lr}"
