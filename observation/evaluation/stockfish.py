import logging
import argparse
import sys
import os


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from typing import Dict
from model.rl.arena import MCTSAgent, StockfishAgent, Arena

logging.basicConfig(level=logging.INFO, format="%(message)s")

def evaluate_vs_stockfish(model_path: str, engine_path: str = "stockfish", depth: int | None = 3, num_games: int = 40, searches: int = 100, elo: int | None = None) -> Dict[str, float]:
    """
    Evaluates a TorchScript model against Stockfish (baseline) and returns detailed metrics.
    If elo is provided, Stockfish will play at that specific UCI_Elo level.
    """
    arena = Arena()
    mcts_agent = MCTSAgent(model_path, searches=searches, temperature=0.0)

    try:
        stockfish_agent = StockfishAgent(engine_path=engine_path, depth=depth, elo=elo)
    except FileNotFoundError:
        logging.error(f"Could not find stockfish at {engine_path}. Is it installed?")
        return {}
    except Exception as e:
        logging.error(f"Stockfish init error: {e}")
        return {}

    logging.info(f"Evaluating {model_path} vs Stockfish (depth {depth}) for {num_games} games...")
    stats = arena.play_match(mcts_agent, stockfish_agent, num_games)

    stockfish_agent.close()

    wins = stats.get("wins", 0.0)
    draws = stats.get("draws", 0.0)
    losses = stats.get("losses", 0.0)

    score = (wins + 0.5 * draws) / num_games if num_games > 0 else 0.0


    win_rate = wins / num_games if num_games > 0 else 0.0
    draw_rate = draws / num_games if num_games > 0 else 0.0
    loss_rate = losses / num_games if num_games > 0 else 0.0

    return {
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score": score,
        "win_rate": win_rate,
        "draw_rate": draw_rate,
        "loss_rate": loss_rate
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, help="Path to TorchScript model")
    parser.add_argument("--games", type=int, default=2, help="Number of games to play")
    parser.add_argument("--stockfish", type=str, default="stockfish", help="Path to stockfish executable")
    parser.add_argument("--depth", type=int, default=None, help="Stockfish depth (leave empty if using ELO)")
    parser.add_argument("--elo", type=int, default=None, help="Stockfish UCI_Elo rating (1320 - 3190)")
    parser.add_argument("--searches", type=int, default=100, help="Number of MCTS searches per move (1 for pure policy)")
    args = parser.parse_args()


    if args.depth is None and args.elo is None:
        args.depth = 3

    metrics = evaluate_vs_stockfish(args.model, args.stockfish, args.depth, args.games, searches=args.searches, elo=args.elo)

    logging.info("--- Final Stats (from MCTS perspective) ---")
    for k, v in metrics.items():
        logging.info(f"{k}: {v}")

if __name__ == "__main__":
    main()
