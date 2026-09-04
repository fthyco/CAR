"""
Self-play worker.

Thin Python wrapper around fast_core.SelfPlaySession.
Manages the C++ session lifecycle and feeds the active ring buffer.

The entire game loop (board state transitions, MCTS search, move sampling)
runs inside C++ / LibTorch. Python's role here is purely orchestration:
  - export a TorchScript checkpoint before launching
  - call run_games() to produce GameRecords
  - push records into the ActiveRingBuffer (and trigger Parquet dumps)
  - call update_model() after each training cycle
"""
from __future__ import annotations

import logging
from pathlib import Path

import fast_core
import torch
from omegaconf import DictConfig

from model.rl.buffer.ring_buffer import ActiveRingBuffer
from model.rl.buffer.parquet_sink import ParquetSink

log = logging.getLogger(__name__)


class SelfPlayWorker:
    """
    Manages a fast_core.SelfPlaySession and a dual-buffer system:

      Active Buffer  — Python deque (ring buffer), feeds training.
      Storage Buffer — Parquet files on disk, feeds analysis.
    """

    def __init__(
        self,
        model_path: str,
        buffer: ActiveRingBuffer,
        sink: ParquetSink,
        use_cuda: bool             = False,
        searches: int              = 200,
        c_puct: float              = 1.25,
        d_alpha: float             = 0.3,
        d_eps: float               = 0.25,
        temperature_cutoff: int    = 30,
        dump_interval_games: int   = 50,
        n_workers: int             = 1,
        mate_search_depth: int     = 0,
    ) -> None:
        self.buffer = buffer
        self.sink   = sink
        self.dump_interval_games = dump_interval_games
        self._games_since_dump   = 0
        self._pending_records: list = []  
        self.model_path = model_path
        self.use_cuda = use_cuda
        self._ts_model = None
        self.last_iteration_metrics = None

        log.info(f"[SelfPlayWorker] Loading model: {model_path}")
        self.session = fast_core.SelfPlaySession(
            model_path        = model_path,
            use_cuda          = use_cuda,
            searches          = searches,
            c_puct            = c_puct,
            d_alpha           = d_alpha,
            d_eps             = d_eps,
            temperature_cutoff= temperature_cutoff,
            n_workers         = n_workers,
            mate_search_depth = mate_search_depth,
        )
        log.info(f"[SelfPlayWorker] Session ready  (workers={n_workers}).")


    def run_iteration(self, num_games: int) -> list:
        """
        Run num_games self-play games in C++, push results into buffers.
        """
        log.info(f"[SelfPlayWorker] Running {num_games} games in C++ (in chunks)...")

        self.session.reset_iteration_metrics()

        chunk_size = self.dump_interval_games
        for i in range(0, num_games, chunk_size):
            chunk_games = min(chunk_size, num_games - i)
            records = self.session.run_games(chunk_games)


            if self._ts_model is None:
                self._ts_model = torch.jit.load(self.model_path)
                self._ts_model.eval()
                if self.use_cuda:
                    self._ts_model.to(torch.device("cuda"))

            for rec in records:
                self.buffer.push_game(rec, self._ts_model)

            self._pending_records.extend(records)
            self._games_since_dump += len(records)


            if self._games_since_dump >= self.dump_interval_games:
                path = self.sink.dump_games(self._pending_records)
                log.info(
                    f"[SelfPlayWorker] Dumped {len(self._pending_records)} games → {path} "
                    f"(total in sink: {self.sink.total_games()} games, "
                    f"{self.sink.total_moves()} moves)"
                )
                self._pending_records = []
                self._games_since_dump = 0

        self.last_iteration_metrics = self.session.get_iteration_metrics()

        log.info(f"[SelfPlayWorker] {num_games} games done.")
        return []

    def update_model(self, new_model_path: str) -> None:
        """
        Hot-swap the TorchScript model inside the C++ session.
        The next call to run_iteration() will use the new weights.
        """
        log.info(f"[SelfPlayWorker] Hot-swapping model → {new_model_path}")
        self.model_path = new_model_path
        self._ts_model = None 
        self.session.update_model(new_model_path)

    def set_baseline_searches(self, searches: int) -> None:
        """
        Set the curriculum baseline search budget for the current iteration.
        """
        log.info(f"[SelfPlayWorker] Setting curriculum baseline searches → {searches}")
        self.session.set_baseline_searches(searches)

    def metrics(self) -> dict:
        if self.last_iteration_metrics is None or self.last_iteration_metrics.count == 0:
            return {}

        m = self.last_iteration_metrics.average()

        return {
            "perf/search_ms": m.search_ms,
            "perf/searches_per_second": m.searches_done / (m.search_ms / 1000.0) if m.search_ms > 0 else 0.0,
            "perf/nodes_per_second": m.nodes_expanded / (m.search_ms / 1000.0) if m.search_ms > 0 else 0.0,
        }


    @classmethod
    def from_cfg(
        cls,
        cfg: DictConfig,
        model_path: str,
        buffer: ActiveRingBuffer,
        sink: ParquetSink,
    ) -> "SelfPlayWorker":
        """Construct from a Hydra config node (cfg.selfplay.worker)."""
        w = cfg.selfplay.worker
        return cls(
            model_path           = model_path,
            buffer               = buffer,
            sink                 = sink,
            use_cuda             = cfg.get("use_cuda", False) and torch.cuda.is_available(),
            searches             = w.searches_per_move,
            c_puct               = cfg.mcts.selection.c_puct,
            d_alpha              = cfg.mcts.noise.alpha,
            d_eps                = cfg.mcts.noise.epsilon,
            temperature_cutoff   = w.temperature_cutoff_move,
            dump_interval_games  = w.get("dump_interval_games", 50),
            n_workers            = w.get("n_workers", 1),
            mate_search_depth   = cfg.mcts.get("mate_search_depth", 0),
        )
