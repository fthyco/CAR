import pytest
import numpy as np


import fast_core

def test_chess_env_initialization():
    env = fast_core.ChessEnv()
    state = env.get_initial_state()


    fen = state.fen()
    assert "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1" in fen

def test_chess_env_encoded_state():
    env = fast_core.ChessEnv()
    state = env.get_initial_state()

    encoded = env.get_encoded_state(state)
    assert len(encoded) == 18 * 8 * 8


    encoded_np = np.array(encoded).reshape(18, 8, 8)
    assert encoded_np.shape == (18, 8, 8)


    assert np.all(encoded_np[12] == 1.0)

def test_chess_env_legal_moves():
    env = fast_core.ChessEnv()
    state = env.get_initial_state()


    moves = env.get_legal_moves(state)


    assert len(moves) == 20

def test_chess_env_value_and_terminated():
    env = fast_core.ChessEnv()
    state = env.get_initial_state()

    value, terminated = env.get_value_and_terminated(state)
    assert terminated == 0.0
    assert value == 0.0

def test_chess_env_next_state():
    env = fast_core.ChessEnv()
    state = env.get_initial_state()


    next_state = env.get_next_state(state, "e2e4")

    fen = next_state.fen()

    assert "b" in fen 
    assert "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR" in fen
