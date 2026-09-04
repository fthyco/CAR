"""
Active Ring Buffer — in-memory training data buffer.

Backed by collections.deque(maxlen=capacity), which provides ring buffer
semantics for free: when full, the oldest entry is automatically evicted.

Each element in the deque is a tuple of:
    state   : list[float]  — encoded board (1152 floats = 18×8×8)
    policy  : list[float]  — MCTS visit distribution (8064 floats)
    value   : float        — retrograde game outcome

Usage:
    buffer = ActiveRingBuffer(capacity=200_000, batch_size=2048)
    for record in fast_core.SelfPlaySession(...).run_games(N):
        buffer.push_game(record)
    states, policies, values = buffer.sample_batch(256)
"""
from __future__ import annotations

import random
from collections import deque
from typing import TYPE_CHECKING

import numpy as np
import torch
from omegaconf import DictConfig

import fast_core
from data.encoded_dataset import MAX_LEGAL_MOVES


class ActiveRingBuffer:
    """
    Thread-unsafe (single-process) in-memory ring buffer for RL training.

    Implements the Plugin interface so it can be instantiated by Hydra
    and report metrics to the MLflow observation layer.
    """

    def __init__(self, capacity: int = 200_000, batch_size: int = 2048) -> None:
        self._buf: deque = deque(maxlen=capacity)
        self.capacity   = capacity
        self.batch_size = batch_size
        self._games_pushed = 0
        self._total_samples_seen = 0
        self._hashes_this_iter = set()
        self._samples_this_iter = 0
        self._games_this_iter = 0
        self._moves_this_iter = 0
        self._current_iteration = 0

        self._env = fast_core.ChessEnv()


    def set_current_iteration(self, iteration: int) -> None:
        self._current_iteration = iteration

    def push_trajectory(
        self,
        state: np.ndarray,
        legal_moves: np.ndarray,
        padding_mask: np.ndarray,
        search_budget: float,
        traj_moves: np.ndarray | list,
        traj_qualities: np.ndarray | list,
        value: float,
        priority: float = 1.0,
        policy: np.ndarray | list | None = None,
    ) -> None:
        """
        Push a single state with its multi-checkpoint search trajectory and validated target policy.
        """
        state_np = np.asarray(state, dtype=np.float32)
        if not state_np.flags['OWNDATA']:
            state_np = state_np.copy()

        if policy is not None:
            policy_target = np.asarray(policy, dtype=np.float32)
            if len(policy_target) < MAX_LEGAL_MOVES:
                p_pad = np.zeros(MAX_LEGAL_MOVES, dtype=np.float32)
                p_pad[:len(policy_target)] = policy_target
                policy_target = p_pad
        else:
            policy_target = np.zeros(MAX_LEGAL_MOVES, dtype=np.float32)
            tm = np.asarray(traj_moves, dtype=np.int64)
            if len(tm) > 0 and 0 <= tm[-1] < MAX_LEGAL_MOVES:
                policy_target[tm[-1]] = 1.0

        tm = np.asarray(traj_moves, dtype=np.int64)
        tq = np.asarray(traj_qualities, dtype=np.float32)

        self._buf.append((
            state_np,
            np.asarray(legal_moves, dtype=np.int64),
            np.asarray(padding_mask, dtype=bool),
            policy_target,
            float(value),
            self._current_iteration,
            float(priority),
            float(search_budget),
            tm,
            tq,
        ))
        self._hashes_this_iter.add(hash(state_np.tobytes()))
        self._samples_this_iter += 1
        self._total_samples_seen += 1

    def push_game(self, record, ts_model=None, search_budget: float = 100.0) -> None:
        """
        Push all moves from a fast_core.GameRecord into the buffer.
        """
        for state, policy, value in zip(record.states, record.policies, record.values):
            state_np = np.asarray(state, dtype=np.float32)
            if not state_np.flags['OWNDATA']:
                state_np = state_np.copy()
            policy_t = np.asarray(policy, dtype=np.float32)

            try:
                env_state = fast_core.EnvironmentState.load_from_encoded(state.tolist() if hasattr(state, 'tolist') else list(state))
                legal_uci = self._env.get_legal_moves(env_state)
            except Exception:
                legal_uci = []
                for idx in range(len(policy_t)):
                    if policy_t[idx] > 0:
                        uci = self._env.idx_to_move.get(idx, "")
                        if uci:
                            legal_uci.append(uci)

            if not legal_uci:
                continue

            legal_indices = []
            for uci in legal_uci:
                idx = self._env.move_to_idx.get(uci, -1)
                if idx != -1:
                    legal_indices.append(idx)

            if not legal_indices:
                continue

            L = len(legal_indices)
            legal_moves = np.zeros(MAX_LEGAL_MOVES, dtype=np.int64)
            padding_mask = np.ones(MAX_LEGAL_MOVES, dtype=bool)

            legal_moves[:L] = legal_indices
            padding_mask[:L] = False

            remapped_policy = np.zeros(MAX_LEGAL_MOVES, dtype=np.float32)
            remapped_policy[:L] = policy_t[legal_indices]

            opt_sum = remapped_policy.sum()
            if opt_sum > 0:
                remapped_policy /= opt_sum
            else:
                remapped_policy[:L] = 1.0 / L

            eps = 1e-8
            m_p = np.clip(remapped_policy[:L], eps, 1.0)
            entropy = -np.sum(m_p * np.log(m_p))
            norm_entropy = entropy / np.log(L) if L > 1 else 0.0

            priority = 0.5 * norm_entropy + 0.5 * 1.0
            empty_traj_m = np.array([], dtype=np.int64)
            empty_traj_q = np.array([], dtype=np.float32)

            self._buf.append((
                state_np, 
                legal_moves, 
                padding_mask, 
                remapped_policy, 
                float(value), 
                self._current_iteration, 
                priority,
                float(search_budget),
                empty_traj_m,
                empty_traj_q
            ))
            self._hashes_this_iter.add(hash(state_np.tobytes()))
            self._samples_this_iter += 1

        self._games_pushed += 1
        self._total_samples_seen += record.num_moves
        self._games_this_iter += 1
        self._moves_this_iter += record.num_moves

    def reset_iteration_stats(self) -> None:
        self._hashes_this_iter.clear()
        self._samples_this_iter = 0
        self._games_this_iter = 0
        self._moves_this_iter = 0

    def load_from_parquet(
        self,
        parquet_dir: str = "data/selfplay",
        max_samples: int | None = None,
        target_iteration: int | None = None,
        num_recent_files: int | None = None,
    ) -> int:
        """
        Hydrate the ring buffer from existing Parquet files on disk.

        This allows resuming training without re-running self-play.
        Reads all parquet files in the directory, decodes the binary-packed
        states/policies, and pushes them into the buffer.

        Args:
            parquet_dir: Directory containing self-play parquet files.
            max_samples: Optional cap on how many positions to load.
                         If None, loads up to the buffer capacity.
            target_iteration: Optional iteration to tag fresh files with.
            num_recent_files: Optional count of newest parquet files to mark as fresh.

        Returns:
            Number of positions loaded.
        """
        import pyarrow.parquet as pq
        from pathlib import Path
        import logging

        log = logging.getLogger(__name__)

        pq_dir = Path(parquet_dir)
        files = sorted(pq_dir.glob("*.parquet"), reverse=True)
        if not files:
            raise FileNotFoundError(f"No parquet files found in {parquet_dir}")

        cap = max_samples or self.capacity
        loaded = 0
        fresh_count = 0
        old_count = 0

        target_iter = target_iteration if target_iteration is not None else self._current_iteration

        for file_idx, pq_file in enumerate(files):
            if loaded >= cap:
                break

            if num_recent_files is not None and file_idx < num_recent_files:
                file_iter = target_iter
            elif num_recent_files is not None:
                file_iter = max(0, target_iter - 1)
            else:
                file_iter = target_iter

            table = pq.read_table(pq_file)
            n_rows = table.num_rows

            states_col   = table.column("state")
            policies_col = table.column("policy")
            values_col   = table.column("value")

            file_loaded = 0
            for i in range(n_rows):
                if loaded >= cap:
                    break

                state_np  = np.frombuffer(states_col[i].as_py(),   dtype=np.float32).copy()
                policy_np = np.frombuffer(policies_col[i].as_py(), dtype=np.float32).copy()
                value     = float(values_col[i].as_py())

                try:
                    env_state = fast_core.EnvironmentState.load_from_encoded(
                        state_np.tolist()
                    )
                    legal_uci = self._env.get_legal_moves(env_state)
                except Exception:
                    legal_uci = []
                    for idx in range(len(policy_np)):
                        if policy_np[idx] > 0:
                            uci = self._env.idx_to_move.get(idx, "")
                            if uci:
                                legal_uci.append(uci)

                if not legal_uci:
                    continue

                legal_indices = []
                for uci in legal_uci:
                    idx = self._env.move_to_idx.get(uci, -1)
                    if idx != -1:
                        legal_indices.append(idx)

                if not legal_indices:
                    continue

                L = len(legal_indices)
                legal_moves  = np.zeros(MAX_LEGAL_MOVES, dtype=np.int64)
                padding_mask = np.ones(MAX_LEGAL_MOVES, dtype=bool)

                legal_moves[:L]  = legal_indices
                padding_mask[:L] = False

                remapped_policy = np.zeros(MAX_LEGAL_MOVES, dtype=np.float32)
                remapped_policy[:L] = policy_np[legal_indices]

                opt_sum = remapped_policy.sum()
                if opt_sum > 0:
                    remapped_policy /= opt_sum
                else:
                    remapped_policy[:L] = 1.0 / L

                priority = 0.5
                empty_traj_m = np.array([], dtype=np.int64)
                empty_traj_q = np.array([], dtype=np.float32)

                self._buf.append((
                    state_np, legal_moves, padding_mask,
                    remapped_policy, value,
                    file_iter, priority,
                    100.0, empty_traj_m, empty_traj_q
                ))
                loaded += 1
                file_loaded += 1

            if file_iter == target_iter:
                fresh_count += file_loaded
            else:
                old_count += file_loaded

            log.info(f"[load_from_parquet] Loaded {file_loaded} positions from {pq_file.name} (tagged iter={file_iter})")

        self._total_samples_seen += loaded
        log.info(
            f"[load_from_parquet] Total: {loaded} positions ({fresh_count} fresh iter={target_iter}, {old_count} old <{target_iter}) "
            f"from {len(files)} file(s) → buffer size = {len(self._buf)}"
        )
        return loaded

    def sample_batch(
        self,
        batch_size: int | None = None,
        device: str = "cpu",
    ):
        """
        Sample a random batch from the buffer.
        """
        n = batch_size or self.batch_size
        if len(self._buf) < n:
            raise ValueError(
                f"Buffer has only {len(self._buf)} samples, "
                f"need at least {n}. Run more self-play games first."
            )

        recent_indices = [i for i, x in enumerate(self._buf) if x[5] == self._current_iteration]
        older_indices = [i for i, x in enumerate(self._buf) if x[5] != self._current_iteration]

        n_recent = min(int(n * 0.75), len(recent_indices))
        n_older = n - n_recent

        if len(older_indices) < n_older:
            n_older = len(older_indices)
            n_recent = min(n - n_older, len(recent_indices))

        def sample_weighted(indices, k):
            if k == 0: return []
            weights = np.array([self._buf[i][6] for i in indices], dtype=np.float64)
            for idx_in_weights, i in enumerate(indices):
                if self._buf[i][5] != self._current_iteration:
                    weights[idx_in_weights] = max(0.01, weights[idx_in_weights] - 0.25)

            w_sum = weights.sum()
            if w_sum > 0:
                weights /= w_sum
            else:
                weights = np.ones(len(indices)) / len(indices)

            return np.random.choice(indices, size=k, replace=(k > len(indices)), p=weights).tolist()

        indices = sample_weighted(recent_indices, n_recent) + sample_weighted(older_indices, n_older)
        samples = [self._buf[i] for i in indices]

        states       = np.array([s[0] for s in samples], dtype=np.float32).reshape(n, 18, 8, 8)
        legal_moves  = np.array([s[1] for s in samples], dtype=np.int64)
        padding_mask = np.array([s[2] for s in samples], dtype=bool)
        policies     = np.array([s[3] for s in samples], dtype=np.float32)
        values       = np.array([s[4] for s in samples], dtype=np.float32).reshape(n, 1)
        search_budgets = np.array([s[7] if len(s) > 7 else 100.0 for s in samples], dtype=np.float32).reshape(n, 1)

        has_traj = any(len(s) > 8 and len(s[8]) > 0 for s in samples)
        if has_traj:
            max_k = max(len(s[8]) for s in samples)
            traj_moves = np.zeros((n, max_k), dtype=np.int64)
            traj_qualities = np.zeros((n, max_k), dtype=np.float32)
            traj_mask = np.zeros((n, max_k), dtype=bool)

            for i, s in enumerate(samples):
                if len(s) > 8:
                    k = len(s[8])
                    if k > 0:
                        traj_moves[i, :k] = s[8]
                        traj_qualities[i, :k] = s[9]
                        traj_mask[i, :k] = True

            return (
                torch.from_numpy(states).to(device),
                torch.from_numpy(legal_moves).to(device),
                torch.from_numpy(padding_mask).to(device),
                torch.from_numpy(search_budgets).to(device),
                torch.from_numpy(policies).to(device),
                torch.from_numpy(values).to(device),
                torch.from_numpy(traj_moves).to(device),
                torch.from_numpy(traj_qualities).to(device),
                torch.from_numpy(traj_mask).to(device),
            )

        return (
            torch.from_numpy(states).to(device),
            torch.from_numpy(legal_moves).to(device),
            torch.from_numpy(padding_mask).to(device),
            torch.from_numpy(policies).to(device),
            torch.from_numpy(values).to(device),
        )

    def __len__(self) -> int:
        return len(self._buf)

    def is_ready(self, min_samples: int | None = None) -> bool:
        """True when the buffer has enough samples to start training."""
        threshold = min_samples or self.batch_size
        return len(self._buf) >= threshold

    def metrics(self) -> dict:
        """Snapshot of buffer health metrics for logging."""
        buf_len = max(1, len(self._buf))
        unique_ratio = len(self._hashes_this_iter) / max(1, self._samples_this_iter)
        replacement_rate = self._samples_this_iter / buf_len
        mean_game_len = self._moves_this_iter / max(1, self._games_this_iter)


        num_draws = sum(1 for x in self._buf if x[4] == 0.0)
        num_white_wins = sum(1 for x in self._buf if x[4] > 0.0)
        draw_rate = num_draws / buf_len
        white_win_rate = num_white_wins / buf_len


        if len(self._buf) > 0:
            mean_iteration_added = sum(x[5] for x in self._buf) / len(self._buf)
            mean_age = self._current_iteration - mean_iteration_added
        else:
            mean_age = 0.0

        return {
            "buffer/size":               len(self._buf),
            "buffer/fill_ratio":         len(self._buf) / self.capacity,
            "buffer/games_pushed":       self._games_pushed,
            "buffer/total_samples_seen": self._total_samples_seen,
            "buffer/unique_ratio":       unique_ratio,
            "buffer/replacement_rate":   replacement_rate,
            "buffer/mean_game_len":      mean_game_len,
            "buffer/draw_rate":          draw_rate,
            "buffer/white_win_rate":     white_win_rate,
            "buffer/mean_age":           mean_age,
        }
