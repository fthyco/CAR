"""
Arena: pits model v(N+1) against model v(N) or Stockfish.
Uses the arena plugin to determine promotion threshold.
"""
from __future__ import annotations

import logging
import chess.engine
import torch
import fast_core
from typing import Dict

log = logging.getLogger(__name__)

class Agent:
    def select_move(self, env_state: fast_core.EnvironmentState) -> str:
        """Return UCI move string."""
        raise NotImplementedError

    def clear(self):
        """Reset internal state/caches between games."""
        pass

class MCTSAgent(Agent):
    def __init__(self, model_path: str, searches: int = 200, use_cuda: bool = False, temperature: float = 0.0, mate_search_depth: int = 0):
        self.mcts = fast_core.FastMCTS(model_path, use_cuda, searches, d_eps=0.0, mate_search_depth=mate_search_depth)
        self.temperature = temperature
        self._env = fast_core.ChessEnv()   

    def select_move(self, env_state: fast_core.EnvironmentState) -> str:
        import numpy as np

        probs = self.mcts.search(env_state, self.temperature, use_asbp=False)

        legal_moves = self._env.get_legal_moves(env_state)
        legal_moves_set = set(legal_moves)


        legal_indices = []
        legal_probs = []
        legal_ucis = []

        for idx, prob in enumerate(probs):
            uci = self._env.idx_to_move.get(idx, "")
            if uci in legal_moves_set and prob > 0:
                legal_indices.append(idx)
                legal_probs.append(prob)
                legal_ucis.append(uci)

        if not legal_ucis:

            return legal_moves[0] if legal_moves else ""

        if self.temperature < 0.01:

            best_i = int(np.argmax(legal_probs))
            return legal_ucis[best_i]
        else:

            p = np.array(legal_probs, dtype=np.float64)
            p /= p.sum()  
            chosen_i = np.random.choice(len(legal_ucis), p=p)
            return legal_ucis[chosen_i]

    def clear(self):
        self.mcts.clear_cache()

class StockfishAgent(Agent):
    def __init__(self, engine_path: str = "stockfish", depth: int | None = 10, time_limit: float | None = None, elo: int | None = None, seed: int | None = None):
        self.engine = chess.engine.SimpleEngine.popen_uci(engine_path)
        self.depth = depth
        self.time_limit = time_limit
        self.elo = elo

        if self.elo is not None:
            self.engine.configure({"UCI_LimitStrength": True, "UCI_Elo": self.elo})
        if seed is not None:
            try:
                self.engine.configure({"Seed": seed})
            except Exception as e:
                import logging
                logging.getLogger(__name__).warning(f"Engine does not support Seed option: {e}")

    def select_move(self, env_state: fast_core.EnvironmentState) -> str:
        board = chess.Board(env_state.fen())
        limit_kwargs = {}
        if self.depth is not None:
            limit_kwargs['depth'] = self.depth
        if self.time_limit is not None:
            limit_kwargs['time'] = self.time_limit
        if not limit_kwargs:
            limit_kwargs['time'] = 0.1

        limit = chess.engine.Limit(**limit_kwargs)
        result = self.engine.play(board, limit)
        return result.move.uci()

    def close(self):
        self.engine.quit()

class Arena:


    OPENING_BOOK = [

        "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",

        "rnbqkbnr/pp1ppppp/8/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",

        "rnbqkbnr/pppp1ppp/4p3/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",

        "rnbqkbnr/pp1ppppp/2p5/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",

        "rnbqkbnr/ppp1pppp/8/3p4/2PP4/8/PP2PPPP/RNBQKBNR b KQkq - 0 2",

        "rnbqkb1r/pppppp1p/5np1/8/2PP4/8/PP2PPPP/RNBQKBNR w KQkq - 0 3",

        "rnbqkbnr/pp2pppp/2p5/3p4/2PP4/8/PP2PPPP/RNBQKBNR w KQkq - 0 3",

        "rnbqkbnr/pppppppp/8/8/2P5/8/PP1PPPPP/RNBQKBNR b KQkq - 0 1",

        "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",

        "r1bqkbnr/pppp1ppp/2n5/4p3/3PP3/5N2/PPP2PPP/RNBQKB1R b KQkq - 0 3",

        "rnbqkb1r/ppp1pppp/3p1n2/8/3PP3/8/PPP2PPP/RNBQKBNR w KQkq - 0 3",

        "rnbqk2r/pppp1ppp/4pn2/8/1bPP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4",

        "rnbqkb1r/p1pp1ppp/1p2pn2/8/2PP4/5N2/PP2PPPP/RNBQKB1R w KQkq - 0 4",

        "rnbqkb1r/ppp1pp1p/5np1/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 0 4",

        "rnbqkbnr/ppppp1pp/8/5p2/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 0 2",

        "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",

        "rnbqkb1r/pppppppp/5n2/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 1 2",

        "rnbqkb1r/pppp1ppp/5n2/4p3/2PP4/8/PP2PPPP/RNBQKBNR w KQkq - 0 3",

        "rnbqkb1r/pppp1ppp/4pn2/8/2PP4/6P1/PP2PP1P/RNBQKBNR b KQkq - 0 3",

        "rnbqkb1r/ppp1pppp/3p1n2/8/3P1B2/5N2/PPP1PPPP/RN1QKB1R b KQkq - 3 3",

        "rnbqkb1r/pppp1ppp/5n2/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",

        "rnbqkbnr/pppp1ppp/8/4p3/4P3/2N5/PPPP1PPP/R1BQKBNR b KQkq - 1 2",

        "rnbqkbnr/pppppppp/8/8/5P2/8/PPPPP1PP/RNBQKBNR b KQkq - 0 1",

        "rnbqkb1r/pp3ppp/2p1pn2/3p4/2PP4/2N2N2/PP2PPPP/R1BQKB1R w KQkq - 0 5",

        "rnbqkb1r/pp1p1ppp/4pn2/2pP4/2P5/8/PP2PPPP/RNBQKBNR w KQkq - 0 4",

        "rnbqkbnr/ppp2ppp/3p4/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 3",

        "rnbqkbnr/pppppp1p/6p1/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",

        "rnbqkbnr/pppppppp/8/8/8/5N2/PPPPPPPP/RNBQKB1R b KQkq - 1 1",

        "r1bqkb1r/pppp1ppp/2n2n2/4p3/4P3/2N2N2/PPPP1PPP/R1BQKB1R w KQkq - 4 4",

        "rnbqkbnr/pp1ppppp/8/2p5/2P5/8/PP1PPPPP/RNBQKBNR w KQkq - 0 2",
    ]

    def __init__(self):
        self.env = fast_core.ChessEnv()

    def play_game(self, white_agent: Agent, black_agent: Agent, start_fen: str | None = None) -> tuple[float, int]:
        """
        Play one game.
        Args:
            start_fen: Optional FEN to start from (for opening book diversity).
                       If None, starts from standard initial position.
        Returns: (1.0 (white wins) / -1.0 (black wins) / 0.0 (draw), num_plies)
        """
        if start_fen is not None:
            env_state = self.env.get_state_from_fen(start_fen)
        else:
            env_state = self.env.get_initial_state()

        num_plies = 0
        while True:
            is_white = env_state.state.turn == 0
            agent = white_agent if is_white else black_agent

            uci = agent.select_move(env_state)
            env_state = self.env.get_next_state(env_state, uci)
            num_plies += 1

            terminated, value = self.env.get_value_and_terminated(env_state)
            if terminated:


                just_moved_white = env_state.state.turn == 1  
                if value == 0.0:
                    return 0.0, num_plies

                return (-value if just_moved_white else value), num_plies

    def play_match(self, agent_a: Agent, agent_b: Agent, num_games: int) -> Dict[str, float]:
        """
        Plays num_games alternating colors between A and B.
        Uses opening book to ensure game diversity (each pair shares the same opening).
        Returns stats from the perspective of agent_a.
        """
        import random
        stats = {"wins": 0.0, "losses": 0.0, "draws": 0.0}


        openings = list(self.OPENING_BOOK)
        random.shuffle(openings)

        total_plies = 0

        for i in range(num_games):

            opening_fen = openings[(i // 2) % len(openings)]

            if i % 2 == 0:
                res, plies = self.play_game(agent_a, agent_b, start_fen=opening_fen)
                if res == 1.0:
                    stats["wins"] += 1
                elif res == -1.0:
                    stats["losses"] += 1
                else:
                    stats["draws"] += 1
            else:
                res, plies = self.play_game(agent_b, agent_a, start_fen=opening_fen)
                if res == -1.0:
                    stats["wins"] += 1
                elif res == 1.0:
                    stats["losses"] += 1
                else:
                    stats["draws"] += 1

            total_plies += plies


            agent_a.clear()
            agent_b.clear()

            log.info(f"[Arena] Game {i+1}/{num_games} complete. Current stats for Agent A: {stats} (plies: {plies})")

        stats["avg_game_length"] = total_plies / max(1, num_games)
        return stats
