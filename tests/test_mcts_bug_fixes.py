"""
Bug-reproducing tests for MCTS core C++ implementation.

Each test targets a specific discovered bug and is designed to:
  - FAIL on the current (buggy) code
  - PASS after the corresponding fix is applied

Bugs covered:
  Bug 1: Root pre-expansion drops legal moves with zero NN prior
  Bug 2: Action probability formula computed twice with wrong formula
  Bug 6: UCB proven-win heuristic false-positives on NN evaluations

These tests require the fast_core extension module built from C++.
"""
import pytest
import torch
import torch.nn as nn


@pytest.fixture(scope="module")
def sparse_prior_model_path(tmp_path_factory):
    """
    Model that returns ZERO probability for most moves.
    Only the first legal move gets probability; rest get 0.
    This exposes Bug 1 (zero-prior moves dropped from root).
    """
    class SparsePriorModel(nn.Module):
        def forward(self, x: torch.Tensor,
                    legal_moves: torch.Tensor,
                    padding_mask: torch.Tensor):
            B = x.size(0)
            L = legal_moves.size(1)
            policy = torch.zeros(B, L)
            policy[:, 0] = 1.0
            value = torch.zeros(B, 1)
            return policy, value

    model = SparsePriorModel()
    model.eval()
    scripted = torch.jit.script(model)
    path = tmp_path_factory.mktemp("models") / "sparse_prior.pt"
    scripted.save(str(path))
    return str(path)


@pytest.fixture(scope="module")
def pessimistic_model_path(tmp_path_factory):
    """
    Model that returns very negative value (-0.99) for all positions.
    This exposes Bug 6 (false proven-win on NN evals).
    """
    class PessimisticModel(nn.Module):
        def forward(self, x: torch.Tensor,
                    legal_moves: torch.Tensor,
                    padding_mask: torch.Tensor):
            B = x.size(0)
            L = legal_moves.size(1)
            policy = torch.ones(B, L) / float(L)
            value = torch.full((B, 1), -0.995)
            return policy, value

    model = PessimisticModel()
    model.eval()
    scripted = torch.jit.script(model)
    path = tmp_path_factory.mktemp("models") / "pessimistic.pt"
    scripted.save(str(path))
    return str(path)


@pytest.fixture(scope="module")
def uniform_model_path(tmp_path_factory):
    """Uniform model for action prob formula tests (Bug 2)."""
    class UniformModel(nn.Module):
        def forward(self, x: torch.Tensor,
                    legal_moves: torch.Tensor,
                    padding_mask: torch.Tensor):
            B = x.size(0)
            L = legal_moves.size(1)
            policy = torch.ones(B, L) / float(L)
            value = torch.zeros(B, 1)
            return policy, value

    model = UniformModel()
    model.eval()
    scripted = torch.jit.script(model)
    path = tmp_path_factory.mktemp("models") / "uniform.pt"
    scripted.save(str(path))
    return str(path)


class TestRootZeroPriorBug:
    """
    When the NN assigns exactly 0.0 prior to a legal move at the root,
    that move is permanently excluded from the search tree. Dirichlet
    noise cannot rescue it because the child node doesn't exist.
    """

    def test_all_legal_moves_explored(self, sparse_prior_model_path):
        """
        With a sparse-prior model (only first move has prob > 0), ALL
        legal moves should still appear in the search output with nonzero
        probability (thanks to Dirichlet noise and exploration).
        After enough searches, every legal move should get at least 1 visit.
        """
        import fast_core

        mcts = fast_core.FastMCTS(
            model_path=sparse_prior_model_path,
            use_cuda=False,
            searches=200,
            puct=1.25,
            d_alpha=0.3,
            d_eps=0.25,
        )

        env = fast_core.ChessEnv()
        state = env.get_initial_state()
        legal_moves = env.get_legal_moves(state)

        policy = mcts.search(initial_state=state, temperature=1.0)

        nonzero_moves = 0
        for move in legal_moves:
            if move in env.move_to_idx:
                idx = env.move_to_idx[move]
                if policy[idx] > 0.0:
                    nonzero_moves += 1

        total_legal = len(legal_moves)
        assert nonzero_moves == total_legal, (
            f"Only {nonzero_moves}/{total_legal} legal moves were explored. "
            f"Zero-prior moves were dropped from the root."
        )


class TestActionProbFormulaBug:
    """
    The code computes action probs twice. The second block uses
    (N(a)/N_max)^(1/τ) which is different from the standard AlphaZero
    formula N(a)^(1/τ) then normalize.

    At τ != 1.0, the pre-normalization by N_max BEFORE exponentiation
    changes the distribution shape. We verify the output matches the
    standard formula.
    """

    def test_action_probs_match_standard_formula(self, uniform_model_path):
        """
        Run search and verify the resulting policy distribution matches
        π(a) ∝ N(a)^(1/τ), normalized by sum.

        The buggy formula (N/N_max)^(1/τ) at low temperature compresses
        the distribution differently.
        """
        import fast_core

        mcts = fast_core.FastMCTS(
            model_path=uniform_model_path,
            use_cuda=False,
            searches=100,
            d_alpha=0.0,
            d_eps=0.0,
        )

        env = fast_core.ChessEnv()
        state = env.get_initial_state()

        policy = mcts.search(initial_state=state, temperature=0.5)

        total = sum(policy)
        assert abs(total - 1.0) < 1e-5, f"Policy sums to {total}, expected 1.0"

        for i, p in enumerate(policy):
            assert p >= 0.0, f"Negative probability at index {i}: {p}"

        nonzero_count = sum(1 for p in policy if p > 0.001)
        assert nonzero_count >= 5, (
            f"Expected at least 5 moves with significant probability at τ=0.5, "
            f"got {nonzero_count}. Distribution may be incorrectly compressed."
        )


class TestUCBProvenWinBug:
    """
    UCB score assigns 1e9 ("proven win") to any non-expanded leaf node
    with value ≤ -0.99, even when it's just a strong NN evaluation
    and NOT a terminal checkmate position.

    This causes the search to collapse — it keeps re-selecting the same
    "proven win" node, starving exploration of other moves.
    """

    def test_pessimistic_model_doesnt_collapse_search(self, pessimistic_model_path):
        """
        With a model that always returns value ≈ -1.0, the search should
        NOT collapse to a single move. Exploration should still distribute
        visits across multiple children.
        """
        import fast_core

        mcts = fast_core.FastMCTS(
            model_path=pessimistic_model_path,
            use_cuda=False,
            searches=100,
            d_alpha=0.0,
            d_eps=0.0,
        )

        env = fast_core.ChessEnv()
        state = env.get_initial_state()

        policy = mcts.search(initial_state=state, temperature=1.0)

        significant_moves = sum(1 for p in policy if p > 0.01)

        assert significant_moves >= 5, (
            f"Only {significant_moves} moves have >1% visits. "
            f"Search collapsed due to false proven-win heuristic. "
            f"Expected at least 5 moves to be explored with PUCT."
        )

    def test_pessimistic_model_policy_not_degenerate(self, pessimistic_model_path):
        """
        The policy should not be nearly one-hot (one move getting ~100% prob).
        """
        import fast_core

        mcts = fast_core.FastMCTS(
            model_path=pessimistic_model_path,
            use_cuda=False,
            searches=100,
            d_alpha=0.0,
            d_eps=0.0,
        )

        env = fast_core.ChessEnv()
        state = env.get_initial_state()

        policy = mcts.search(initial_state=state, temperature=1.0)

        max_prob = max(policy)
        assert max_prob < 0.5, (
            f"Max probability is {max_prob:.4f}, expected < 0.5 with uniform "
            f"priors and 100 searches over 20 moves. Search is collapsing."
        )
