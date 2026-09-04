import pytest
import torch
import numpy as np
from pathlib import Path
import tempfile

from model.contextual_policy import ContextualPolicy
from model.sl.trainer import export_torchscript
from model.sl.async_mcts import select_checkpoints
import fast_core


def test_select_checkpoints():
    """Verify linear and geometric checkpoint strategies."""
    ckpts_linear = select_checkpoints(400, 8, strategy="linear")
    assert len(ckpts_linear) == 8
    assert ckpts_linear[-1] == 400
    assert ckpts_linear == [50, 100, 150, 200, 250, 300, 350, 400]

    ckpts_geo = select_checkpoints(400, 8, strategy="geometric")
    assert len(ckpts_geo) == 8
    assert ckpts_geo[-1] == 400
    assert ckpts_geo == [3, 6, 12, 25, 50, 100, 200, 400]


def test_car_budget_conditioning():
    """Verify that ContextualPolicy produces different logits and values for different budgets."""
    model = ContextualPolicy(
        d_model=64,
        board_encoder={"num_layers": 2, "num_filters": 32},
        cross_attention={"num_layers": 1, "num_heads": 4, "dropout": 0.0},
        move_encoder={"embedding_dim": 64, "structural_dim": 16, "tactical_dim": 16, "positional_dim": 16, "semantic_dim": 16, "mixer_hidden_dim": 64, "mixer_layers": 1},
    )
    model.eval()

    B = 2
    x = torch.randn(B, 18, 8, 8)
    legal_moves = torch.zeros(B, 256, dtype=torch.long)
    legal_moves[:, :20] = torch.randint(0, 1972, (B, 20))
    padding_mask = torch.ones(B, 256, dtype=torch.bool)
    padding_mask[:, :20] = False

    b_low = torch.full((B, 1), 25.0)
    b_high = torch.full((B, 1), 400.0)

    with torch.no_grad():
        logits_low, val_low, _ = model(x, legal_moves, padding_mask, search_budget=b_low)
        logits_high, val_high, _ = model(x, legal_moves, padding_mask, search_budget=b_high)

    assert not torch.allclose(logits_low[:, :20], logits_high[:, :20]), "Budget conditioning had no effect on policy logits"
    assert not torch.allclose(val_low, val_high), "Budget conditioning had no effect on value predictions"


def test_torchscript_export_and_fast_mcts_trajectory():
    """Verify TorchScript export with budget conditioning and FastMCTS trajectory search."""
    model = ContextualPolicy(
        d_model=64,
        board_encoder={"num_layers": 1, "num_filters": 32},
        cross_attention={"num_layers": 1, "num_heads": 2, "dropout": 0.0},
        move_encoder={"embedding_dim": 64, "structural_dim": 16, "tactical_dim": 16, "positional_dim": 16, "semantic_dim": 16, "mixer_hidden_dim": 64, "mixer_layers": 1},
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        ts_path = Path(tmpdir) / "model.pt"
        export_torchscript(model, ts_path)
        assert ts_path.exists()

        searcher = fast_core.FastMCTS(
            model_path=str(ts_path),
            use_cuda=False,
            searches=50,
            puct=1.25,
        )

        env = fast_core.ChessEnv()
        state = env.get_initial_state()

        ckpts = [10, 20, 35, 50]
        traj_moves, traj_policies, probs, val = searcher.search_trajectory(state, total_budget=50, checkpoints=ckpts)

        assert len(traj_moves) == len(ckpts), f"Expected {len(ckpts)} moves, got {len(traj_moves)}"
        assert len(traj_policies) == len(ckpts), f"Expected {len(ckpts)} checkpoint policies, got {len(traj_policies)}"
        assert all(len(p) == env.action_size for p in traj_policies), "Checkpoint policy length mismatch"
        assert all(isinstance(m, str) and len(m) >= 4 for m in traj_moves), "Invalid move strings returned"
        assert len(probs) == env.action_size
        assert isinstance(val, float)
