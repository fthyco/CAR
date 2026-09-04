"""
value_encoder.py

Evaluates chess positions using Stockfish at a fixed depth and returns
a scalar value in [-1, 1] from the perspective of the side to move
and the best move in SAN format.

Conversion: tanh(centipawns / 400)
  - Mate in N  →  +1.0
  - Mated in N →  -1.0
  - Drawn/equal position → ~0.0
"""

import math
import os
import shutil
from pathlib import Path
import chess
import chess.engine


def find_stockfish_binary(custom_path: str | None = None) -> str:
    candidates = []
    if custom_path:
        candidates.append(custom_path)
    which_path = shutil.which("stockfish")
    if which_path:
        candidates.append(which_path)
    candidates.extend([
        "/usr/games/stockfish",
        "/usr/bin/stockfish",
        "/usr/local/bin/stockfish",
        "/opt/homebrew/bin/stockfish",
        "stockfish",
        "stockfish_binary",
    ])
    for cand in candidates:
        p = Path(cand)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p.absolute())
        if shutil.which(cand):
            return cand
    return custom_path or "stockfish"


STOCKFISH_DEFAULT_PATH = find_stockfish_binary()


class ValueEncoder:
    """
    Wraps a Stockfish process and evaluates positions at a fixed depth.
    Use as a context manager to ensure the engine is properly closed.

        with ValueEncoder(depth=7) as encoder:
            value, best_move = encoder.evaluate_and_get_best_move(fen)
    """

    def __init__(self, engine_path: str | None = None, depth: int = 7):
        self.depth = depth
        resolved_path = find_stockfish_binary(engine_path)
        self.engine = chess.engine.SimpleEngine.popen_uci(resolved_path)
        self.engine.configure({"Threads": 1, "Hash": 16})

    def evaluate_and_get_best_move(self, fen: str) -> tuple[float, str]:
        """
        Evaluate a position and return a tuple (value, best_move_san).
        The value is from the perspective of the SIDE TO MOVE.
          +1.0 = current player is winning
          -1.0 = current player is losing
           0.0 = equal (or fallback on error)
        """
        try:
            board = chess.Board(fen)
            info = self.engine.analyse(board, chess.engine.Limit(depth=self.depth))
            score = info["score"].pov(board.turn)   

            best_move = info.get("pv", [None])[0]
            san_move = board.san(best_move) if best_move else ""

            if score.is_mate():
                val = 1.0 if score.mate() > 0 else -1.0
            else:
                cp = score.score()
                if cp is None:
                    val = 0.0
                else:
                    val = math.tanh(cp / 400.0)

            return val, san_move

        except Exception:
            return 0.0, ""   

    def evaluate_top_k(self, fen: str, k: int = 5, temperature: float = 1.0) -> tuple[float, list[str], list[float]]:
        """
        Evaluate a position and return top k moves with their soft probabilities.
        Returns (value, moves_san, probs)
        """
        try:
            board = chess.Board(fen)
            infos = self.engine.analyse(board, chess.engine.Limit(depth=self.depth), multipv=k)

            if not infos:
                return 0.0, [], []


            best_info = infos[0]
            best_score = best_info["score"].pov(board.turn)

            if best_score.is_mate():
                val = 1.0 if best_score.mate() > 0 else -1.0
            else:
                cp = best_score.score()
                if cp is None:
                    val = 0.0
                else:
                    val = math.tanh(cp / 400.0)

            moves_san = []
            cp_scores = []

            for info in infos:
                score = info["score"].pov(board.turn)
                pv = info.get("pv", [])
                if not pv:
                    continue
                move = pv[0]
                moves_san.append(board.san(move))

                if score.is_mate():

                    mate_dist = score.mate()
                    cp = 10000 if mate_dist > 0 else -10000
                else:
                    cp = score.score()
                    if cp is None:
                        cp = 0.0
                cp_scores.append(cp)

            if not cp_scores:
                return val, [], []


            max_cp = max(cp_scores)
            exp_scores = [math.exp((cp - max_cp) / temperature) for cp in cp_scores]
            sum_exp = sum(exp_scores)
            probs = [exp / sum_exp for exp in exp_scores]

            return val, moves_san, probs

        except Exception:
            return 0.0, [], []

    def close(self):
        self.engine.quit()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
