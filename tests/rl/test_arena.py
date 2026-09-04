import pytest
from unittest.mock import MagicMock, patch

from model.rl.arena import MCTSAgent, StockfishAgent, Arena
import fast_core

def test_mcts_agent():
    with patch('fast_core.FastMCTS') as MockMCTS, patch('fast_core.ChessEnv') as MockEnv:
        mock_mcts = MockMCTS.return_value
        mock_mcts.search.return_value = [0.1, 0.9, 0.0]

        mock_env = MockEnv.return_value
        mock_env.get_legal_moves.return_value = ["e2e4", "e7e5"]
        mock_env.idx_to_move = {0: "e2e4", 1: "e7e5"}

        agent = MCTSAgent("dummy_path")
        agent._env = mock_env

        move = agent.select_move(MagicMock())
        assert move == "e7e5"

        agent.clear()
        mock_mcts.clear_cache.assert_called_once()

def test_arena_play_game():
    arena = Arena()

    agent_a = MagicMock()
    agent_a.select_move.side_effect = ["e2e4"] * 100

    agent_b = MagicMock()
    agent_b.select_move.side_effect = ["e7e5"] * 100

    arena.env = MagicMock()


    initial_state = MagicMock()
    initial_state.state.turn = 0 
    arena.env.get_initial_state.return_value = initial_state

    next_state = MagicMock()
    next_state.state.turn = 1 
    arena.env.get_next_state.return_value = next_state

    arena.env.get_value_and_terminated.side_effect = [
        (0.0, 0.0), 
        (1.0, 1.0) 
    ]

    res, plies = arena.play_game(agent_a, agent_b)
    assert res == -1.0 or res == 1.0

def test_arena_play_match():
    arena = Arena()
    arena.play_game = MagicMock(side_effect=[(1.0, 10), (-1.0, 15), (0.0, 20), (1.0, 10)])

    agent_a = MagicMock()
    agent_b = MagicMock()

    stats = arena.play_match(agent_a, agent_b, num_games=3)


    assert stats["wins"] == 2
    assert stats["draws"] == 1
    assert stats["losses"] == 0
