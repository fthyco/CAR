"""
Arena promotion plugin — wraps Arena + MCTSAgent into the Plugin contract.
Plays N games between challenger and reigning champion to decide promotion.
"""
from typing import Optional
from omegaconf import DictConfig
from model.base_state import Plugin, Context, Result
from model.rl.arena import Arena, MCTSAgent
import logging

log = logging.getLogger(__name__)

class FixedArena(Plugin):
    def __init__(self, num_games: int = 40, win_threshold: float = 0.55, mcts_searches: int = 200, mate_search_depth: int = 2):
        self.num_games = num_games
        self.win_threshold = win_threshold
        self.mcts_searches = mcts_searches
        self.mate_search_depth = mate_search_depth
        self.best_model_path: Optional[str] = None
        self._last_metrics = {}

    def configure(self, cfg: DictConfig) -> None:
        self.num_games = cfg.get("num_games", 40)
        self.win_threshold = cfg.get("win_threshold", 0.55)
        self.mcts_searches = cfg.get("mcts_searches", 200)
        self.mate_search_depth = cfg.get("mate_search_depth", 2)

    def execute(self, context: Context) -> Result:
        challenger_path = context.extra.get("new_model_path")
        if not challenger_path:
            raise ValueError("FixedArena requires 'new_model_path' in context.extra")

        if self.best_model_path is None:
            log.info(f"[FixedArena] First model is automatically the champion: {challenger_path}")
            self.best_model_path = challenger_path
            self._last_metrics = {
                "arena/win_rate": 1.0,
                "arena/promoted": 1.0,
            }
            return Result(value=True, meta={"win_rate": 1.0})

        log.info(f"[FixedArena] Evaluating challenger vs champion for {self.num_games} games...")
        arena = Arena()
        champ_agent = MCTSAgent(self.best_model_path, searches=self.mcts_searches, temperature=0.0, mate_search_depth=self.mate_search_depth)
        challenger_agent = MCTSAgent(challenger_path, searches=self.mcts_searches, temperature=0.0, mate_search_depth=self.mate_search_depth)

        stats = arena.play_match(agent_a=challenger_agent, agent_b=champ_agent, num_games=self.num_games)


        win_rate = (stats["wins"] + 0.5 * stats["draws"]) / self.num_games

        promoted = win_rate > self.win_threshold
        log.info(f"[FixedArena] Challenger win rate: {win_rate:.3f}. Promoted: {promoted}")

        if promoted:
            self.best_model_path = challenger_path

        self._last_metrics = {
            "arena/win_rate": win_rate,
            "arena/promoted": 1.0 if promoted else 0.0,
            "arena/wins": stats["wins"],
            "arena/losses": stats["losses"],
            "arena/draws": stats["draws"],
            "arena/draw_rate": stats["draws"] / max(1, self.num_games),
            "arena/avg_game_len": stats.get("avg_game_length", 0.0),
        }

        return Result(value=promoted, meta=self._last_metrics.copy())

    def metrics(self) -> dict:
        return self._last_metrics
