"""
move_encoder.py

Encodes a chess move into a one-hot policy vector of size ACTION_SIZE (8064).
Uses fast_core's move_to_idx table to guarantee index consistency with the MCTS.
"""

import numpy as np
import chess
import torch          
import fast_core


_ENV        = fast_core.ChessEnv()
_MOVE_TO_IDX = _ENV.move_to_idx
_IDX_TO_MOVE = _ENV.idx_to_move
ACTION_SIZE  = _ENV.action_size   


def san_to_idx(board: chess.Board, san_move: str) -> int:
    """
    Convert a SAN move (e.g. 'Nf3', 'O-O') to a policy index in [0, ACTION_SIZE).
    Strips PGN annotations ('!', '?', '?!', '!?') before parsing.
    Returns -1 if the move is invalid or not in the index table.
    """
    try:
        clean = san_move.strip().replace("!", "").replace("?", "")
        move  = board.parse_san(clean)
        uci   = move.uci()
        return _MOVE_TO_IDX.get(uci, -1)
    except Exception:
        return -1


def policy_bytes(move_idx: int) -> bytes:
    """
    Build a one-hot policy vector and return it as packed float32 bytes.
    """
    policy = np.zeros(ACTION_SIZE, dtype=np.float32)
    policy[move_idx] = 1.0
    return policy.tobytes()


def soft_policy_bytes(indices: list[int], probs: list[float]) -> bytes:
    """
    Build a soft policy vector from a list of indices and their probabilities,
    and return it as packed float32 bytes.
    """
    policy = np.zeros(ACTION_SIZE, dtype=np.float32)
    for idx, prob in zip(indices, probs):
        policy[idx] = prob
    return policy.tobytes()


def idx_to_uci(idx: int) -> str:
    """Convert a policy index back to a UCI string."""
    return _IDX_TO_MOVE.get(idx, "")
