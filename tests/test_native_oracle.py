"""Audit the legacy native environment against python-chess.

These tests characterize baseline behavior, rather than changing it.
"""
import random

import chess
import fast_core
import pytest


def assert_legal_parity(env, state, board):
    actual = set(env.get_legal_moves(state))
    expected = {move.uci() for move in board.legal_moves}
    assert actual == expected, (
        f"{board.fen()} missing={sorted(expected - actual)} "
        f"extra={sorted(actual - expected)}"
    )


@pytest.mark.parametrize("fen", [
    chess.STARTING_FEN,
    "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
    "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2",
    "4k3/P7/8/8/8/8/7p/4K3 w - - 0 1",
    "7k/6Q1/5K2/8/8/8/8/8 b - - 0 1",
    "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
])
def test_special_legal_positions(fen):
    env = fast_core.ChessEnv()
    board = chess.Board(fen)
    state = env.get_state_from_fen(fen)
    assert_legal_parity(env, state, board)
    for move in board.legal_moves:
        expected = board.copy()
        expected.push(move)
        child = env.get_next_state(state, move.uci())
        assert child.fen() == expected.fen(en_passant="fen")
        assert_legal_parity(env, child, expected)


@pytest.mark.parametrize("seed", [42, 123, 456, 789])
def test_random_legal_trajectory(seed):
    rng = random.Random(seed)
    board = chess.Board()
    env = fast_core.ChessEnv()
    state = env.get_initial_state()
    for _ in range(80):
        assert_legal_parity(env, state, board)
        if board.is_game_over():
            break
        move = rng.choice(sorted(board.legal_moves, key=lambda m: m.uci()))
        board.push(move)
        state = env.get_next_state(state, move.uci())
        assert state.fen() == board.fen(en_passant="fen")
