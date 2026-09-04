import pytest
import fast_core

def test_mcts_initialization(dummy_model_path):
    if dummy_model_path is None:
        pytest.skip("PyTorch not available to generate dummy model")

    mcts = fast_core.FastMCTS(
        model_path=dummy_model_path,
        use_cuda=False,
        searches=10,
        puct=1.25,
        d_alpha=0.3,
        d_eps=0.25
    )

    assert mcts.num_searches == 10
    assert mcts.c_puct == pytest.approx(1.25)
    assert mcts.dirichlet_alpha == pytest.approx(0.3)

def test_mcts_search(dummy_model_path, starting_fen):
    if dummy_model_path is None:
        pytest.skip("PyTorch not available")

    mcts = fast_core.FastMCTS(
        model_path=dummy_model_path,
        use_cuda=False,
        searches=10
    )

    env = fast_core.ChessEnv()
    state = env.get_initial_state()


    policy = mcts.search(initial_state=state, temperature=1.0)


    assert len(policy) > 0
    assert isinstance(policy[0], float)


    assert abs(sum(policy) - 1.0) < 1e-5


    mcts.clear_cache()

def test_mcts_fpu_behavior(tmp_path):
    """
    Test First Play Urgency (FPU) behavior by providing a model that returns 
    a non-zero value. Unvisited children in the MCTS tree will inherit this 
    parent value as their FPU. We ensure the search handles this correctly.
    """
    try:
        import torch
        import torch.nn as nn

        class FPUDummyModel(nn.Module):
            def forward(self, x, legal_moves, padding_mask):
                batch = x.size(0)
                L = legal_moves.size(1)
                policy = torch.ones(batch, L) / float(L)

                value = torch.full((batch, 1), 0.8)
                descriptors = torch.zeros(batch, L, 8)
                return policy, value, descriptors

        model = FPUDummyModel()
        model.eval()
        scripted = torch.jit.script(model)

        model_path = str(tmp_path / "fpu_dummy.pt")
        scripted.save(model_path)
    except ImportError:
        pytest.skip("PyTorch not available")

    import fast_core
    mcts = fast_core.FastMCTS(
        model_path=model_path,
        use_cuda=False,
        searches=20  
    )

    env = fast_core.ChessEnv()
    state = env.get_initial_state()


    policy = mcts.search(initial_state=state, temperature=1.0)

    assert len(policy) > 0
    assert abs(sum(policy) - 1.0) < 1e-5
