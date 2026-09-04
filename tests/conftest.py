"""
Global pytest fixtures shared across the entire test suite.
"""
import pytest
import torch
import torch.nn as nn


@pytest.fixture
def starting_fen():
    return "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


@pytest.fixture
def empty_fen():
    return "8/8/8/8/8/8/8/8 w - - 0 1"


@pytest.fixture
def mate_in_one_fen():

    return "rnbqkbnr/pppp1ppp/8/4p3/5PP1/8/PPPPP2P/RNBQKBNR b KQkq g3 0 2"


@pytest.fixture
def endgame_fen():

    return "8/8/8/4k3/8/8/4K3/4R3 w - - 0 1"


@pytest.fixture(scope="session")
def dummy_model_path(tmp_path_factory):
    """
    A TorchScript model that:
      - Accepts (state, legal_moves, padding_mask) matching the real ContextualPolicy
        RL export signature.
      - Returns (policy_logits [B, L], value [B, 1])  — uniform / zero.
    Used for C++ MCTS tests without needing a real checkpoint.
    """
    try:
        import torch
        import torch.nn as nn

        class DummyModel(nn.Module):
            def forward(self, x: torch.Tensor,
                        legal_moves: torch.Tensor,
                        padding_mask: torch.Tensor):
                B = x.size(0)
                L = legal_moves.size(1)
                policy = torch.ones(B, L) / float(L)
                value  = torch.zeros(B, 1)
                return policy, value


        model = DummyModel()
        model.eval()
        scripted = torch.jit.script(model)
        path = tmp_path_factory.mktemp("models") / "dummy.pt"
        scripted.save(str(path))
        return str(path)
    except ImportError:
        return None


@pytest.fixture(scope="session")
def biased_model_path(tmp_path_factory):
    """
    A TorchScript model that returns a strongly biased policy (first move gets
    all probability) and a high positive value.  Used to test deterministic
    move selection in MCTSAgent.
    """
    try:
        import torch
        import torch.nn as nn

        class BiasedModel(nn.Module):
            def forward(self, x: torch.Tensor,
                        legal_moves: torch.Tensor,
                        padding_mask: torch.Tensor):
                B = x.size(0)
                L = legal_moves.size(1)

                logits = torch.zeros(B, L)
                logits[:, 0] = 100.0
                value  = torch.full((B, 1), 0.9)
                return logits, value


        model = BiasedModel()
        model.eval()
        scripted = torch.jit.script(model)
        path = tmp_path_factory.mktemp("models") / "biased.pt"
        scripted.save(str(path))
        return str(path)
    except ImportError:
        return None


@pytest.fixture(scope="session")
def tiny_model():
    """
    A real ContextualPolicy with minimal dimensions so unit tests run fast
    on CPU without needing a saved checkpoint.
    """
    from model.contextual_policy import ContextualPolicy
    model = ContextualPolicy(
        in_channels=18,
        d_model=64,
        board_encoder={"num_layers": 2},
        move_encoder={
            "embedding_dim": 64,
            "structural_dim": 16,
            "tactical_dim": 16,
            "positional_dim": 16,
            "semantic_dim": 16,
            "mixer_hidden_dim": 64,
            "mixer_layers": 2,
        },
        cross_attention={"num_layers": 2, "num_heads": 4, "dropout": 0.0},
        ffn={"expansion_ratio": 2, "activation": "gelu", "dropout": 0.0},
        score_head={"hidden_dim": 32, "num_layers": 2},
        value_head={"hidden_dim": 32, "num_layers": 2},
        descriptor_head={"enabled": True, "hidden_dim": 32, "out_dim": 8},
    )
    model.eval()
    return model


@pytest.fixture(scope="session")
def tiny_model_with_self_attn():
    """ContextualPolicy with MoveSelfAttention enabled."""
    from model.contextual_policy import ContextualPolicy
    model = ContextualPolicy(
        in_channels=18,
        d_model=64,
        board_encoder={"num_layers": 2},
        move_encoder={
            "embedding_dim": 64,
            "structural_dim": 16,
            "tactical_dim": 16,
            "positional_dim": 16,
            "semantic_dim": 16,
            "mixer_hidden_dim": 64,
            "mixer_layers": 2,
        },
        cross_attention={"num_layers": 2, "num_heads": 4, "dropout": 0.0},
        ffn={"expansion_ratio": 2, "dropout": 0.0},
        score_head={"hidden_dim": 32, "num_layers": 2},
        value_head={"hidden_dim": 32, "num_layers": 2},
        self_attention={"enabled": True, "num_layers": 1, "num_heads": 4, "dropout": 0.0},
    )
    model.eval()
    return model


@pytest.fixture
def standard_batch():
    """
    Returns a dict of tensors matching a typical training mini-batch:
      B=4, L=20 legal moves, 18-plane board.
    """
    B, L = 4, 20
    state        = torch.randn(B, 18, 8, 8)
    legal_moves  = torch.randint(0, 8064, (B, L))
    padding_mask = torch.zeros(B, L, dtype=torch.bool)
    padding_mask[:, -3:] = True        
    elo          = torch.rand(B, 1)
    return {
        "state": state,
        "legal_moves": legal_moves,
        "padding_mask": padding_mask,
        "elo": elo,
    }
