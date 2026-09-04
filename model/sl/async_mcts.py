import os
import shutil
import time
import threading
import gc
import math
import random
import logging
from pathlib import Path

import numpy as np
import torch
import pyarrow.parquet as pq
import hydra
from omegaconf import DictConfig, OmegaConf
import chess
import chess.engine

import fast_core

from model.sl.trainer import SLTrainer, export_torchscript
from model.rl.trainer import RLTrainer
from model.rl.buffer.ring_buffer import ActiveRingBuffer

MAX_LEGAL_MOVES = 256


def find_stockfish_binary(custom_path: str | None = None) -> str:
    """Find Stockfish binary path across standard installation locations."""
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


def select_checkpoints(total_budget: int, top_k: int, strategy: str = "linear") -> list[int]:
    """
    Select K checkpoint budgets along the MCTS search trajectory (1 <= K <= total_budget).
    """
    if top_k <= 1 or total_budget <= 1:
        return [max(1, total_budget)]
    top_k = min(top_k, total_budget)

    if strategy == "geometric":
        ckpts = []
        for i in range(1, top_k + 1):
            val = max(1, round(total_budget * (0.5 ** (top_k - i))))
            if not ckpts or val > ckpts[-1]:
                ckpts.append(val)
        if ckpts[-1] != total_budget:
            ckpts[-1] = total_budget
        return sorted(list(set(ckpts)))
    else:
        step = total_budget / float(top_k)
        ckpts = [max(1, round(i * step)) for i in range(1, top_k + 1)]
        ckpts[-1] = total_budget
        return sorted(list(set(ckpts)))


def evaluate_search_quality(sf_engine, fen: str, move_uci: str, depth: int = 7) -> float:
    """
    Evaluate the quality q(N_k) in [-1.0, 1.0] of playing move_uci in position fen.
    Higher q = better decision from the perspective of the player making the move.
    """
    if not sf_engine or not move_uci:
        return 0.0
    try:
        board = chess.Board(fen)
        move = chess.Move.from_uci(move_uci)
        if move not in board.legal_moves:
            return -1.0

        orig_turn = board.turn
        board.push(move)

        if board.is_checkmate():
            return 1.0
        if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_draw():
            return 0.0

        info = sf_engine.analyse(board, chess.engine.Limit(depth=depth))
        score = info["score"].pov(orig_turn)
        if score.is_mate():
            return 1.0 if score.mate() > 0 else -1.0
        cp = score.score()
        if cp is None:
            return 0.0
        return float(math.tanh(cp / 400.0))
    except Exception:
        return 0.0


def evaluate_position_value(sf_engine, fen: str, depth: int = 7) -> float:
    """
    Evaluate the static reference value v_reference in [-1.0, 1.0] of position fen.
    """
    if not sf_engine:
        return 0.0
    try:
        board = chess.Board(fen)
        info = sf_engine.analyse(board, chess.engine.Limit(depth=depth))
        score = info["score"].pov(board.turn)
        if score.is_mate():
            return 1.0 if score.mate() > 0 else -1.0
        cp = score.score()
        if cp is None:
            return 0.0
        return float(math.tanh(cp / 400.0))
    except Exception:
        return 0.0


def synthesize_validated_target_policy(
    mcts_policy_slots: np.ndarray,
    candidate_qualities: dict[int, float],
    beta: float = 2.0,
) -> np.ndarray:
    r"""
    Combine MCTS visit distribution with Stockfish candidate correctness scores:
    pi*(a) \propto pi_MCTS(a) * exp(beta * q(a))
    """
    target_policy = np.asarray(mcts_policy_slots, dtype=np.float32).copy()
    weights = np.zeros_like(target_policy)
    for slot_idx, q in candidate_qualities.items():
        if 0 <= slot_idx < len(weights):
            weights[slot_idx] = q

    mask = target_policy > 0
    if np.any(mask):
        logits = np.log(np.maximum(target_policy, 1e-8)) + beta * weights
        logits[~mask] = -1e9
        logits = logits - np.max(logits[mask])
        exp_logits = np.exp(logits)
        exp_logits[~mask] = 0.0
        sum_exp = np.sum(exp_logits)
        if sum_exp > 0:
            target_policy = exp_logits / sum_exp
    return target_policy


class SingleRec:
    def __init__(self, s, p, v):
        self.states = [s]
        self.policies = [p]
        self.values = [v]
        self.num_moves = 1


def run_async_sl_mcts(cfg: DictConfig, model: torch.nn.Module, device: str, logger) -> None:
    log = logging.getLogger(__name__)
    log.info("Starting True Asynchronous SL-MCTS Pipeline (Search-Oriented CAR Learning)...")

    sl_mcts_cfg = cfg.sl_mcts
    search_learn_cfg = cfg.get("search_learning", {})
    torch.set_num_threads(sl_mcts_cfg.get("threads", 6))

    ckpt_dir = Path(sl_mcts_cfg.get("checkpoint_dir", "checkpoints/sl_mcts"))
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    buffer = ActiveRingBuffer(
        capacity=sl_mcts_cfg.get("replay_buffer_capacity", 150000),
        batch_size=sl_mcts_cfg.get("batch_size", 128)
    )
    buffer.set_current_iteration(1)

    buffer_lock = threading.Lock()

    orig_push = buffer.push_game
    def ts_push(*args, **kwargs):
        with buffer_lock:
            orig_push(*args, **kwargs)
    buffer.push_game = ts_push

    orig_push_traj = buffer.push_trajectory
    def ts_push_traj(*args, **kwargs):
        with buffer_lock:
            orig_push_traj(*args, **kwargs)
    buffer.push_trajectory = ts_push_traj

    orig_sample = buffer.sample_batch
    def ts_sample(*args, **kwargs):
        with buffer_lock:
            return orig_sample(*args, **kwargs)
    buffer.sample_batch = ts_sample

    orig_len = buffer.__len__
    def ts_len():
        with buffer_lock:
            return orig_len()
    buffer.__len__ = ts_len

    trainer = RLTrainer(model=model, cfg=cfg, device=device)

    resume_path = sl_mcts_cfg.get("resume_from", None)
    if resume_path:
        override_lr = sl_mcts_cfg.get("override_lr", False)
        log.info(f"Resuming SL-MCTS from checkpoint: {resume_path} (override_lr={override_lr})")
        trainer._sl.load_checkpoint(resume_path, override_lr=override_lr)

    if cfg.training.get("freeze_backbone", False):
        log.info("Backbone freezing is active (see trainer logs).")

    ts_path = ckpt_dir / "async_model_init.torchscript.pt"
    export_torchscript(model, ts_path)

    stop_event = threading.Event()
    shared_state = {
        "latest_ts": str(ts_path.absolute()),
        "needs_swap": False,
        "positions_searched": 0,
        "train_steps": 0,
        "max_positions": sl_mcts_cfg.get("num_positions", 2000),
        "export_interval": 15,
        "start_time": time.time(),
        "search_finished": False,
    }

    def search_worker():
        worker_log = logging.getLogger("SearchWorker")
        worker_log.info("Started SearchWorker.")

        searches_per_pos = sl_mcts_cfg.get("searches_per_position", 200)
        stockfish_k = search_learn_cfg.get("stockfish_eval_top_k", 50)
        min_budget = search_learn_cfg.get("min_budget", 25)
        max_budget = search_learn_cfg.get("max_budget", searches_per_pos)
        strategy = search_learn_cfg.get("checkpoint_strategy", "linear")
        sf_depth = search_learn_cfg.get("stockfish_depth", 5)
        sf_path = find_stockfish_binary(cfg.get("stockfish_path", None))

        sf_engine = None
        try:
            sf_engine = chess.engine.SimpleEngine.popen_uci(sf_path)
            sf_engine.configure({"Threads": 1, "Hash": 16})
            worker_log.info(f"Stockfish evaluator initialized at {sf_path} (depth={sf_depth}).")
        except Exception as e:
            worker_log.warning(f"Stockfish engine not available at '{sf_path}' ({e}). Using MCTS value fallback.")

        def _build(cur_searches):
            return fast_core.FastMCTS(
                model_path        = str(shared_state["latest_ts"]),
                use_cuda          = (device == "cuda"),
                searches          = cur_searches,
                puct              = cfg.mcts.selection.get("c_puct", 1.5),
                d_alpha           = 0.3,
                d_eps             = 0.25,
                mate_search_depth = cfg.mcts.get("mate_search_depth", 0),
            )

        try:
            searcher = _build(searches_per_pos)
        except Exception as e:
            worker_log.error(f"Failed to load initial TorchScript model: {e}")
            if sf_engine:
                sf_engine.quit()
            stop_event.set()
            return

        env = fast_core.ChessEnv()

        encoded_dir = Path(hydra.utils.to_absolute_path(sl_mcts_cfg.get("parquet_dir")))
        if encoded_dir.is_file():
            epoch_files = [encoded_dir]
        else:
            epoch_files = sorted(encoded_dir.glob("*.parquet"))
            if not epoch_files: epoch_files = sorted(encoded_dir.rglob("*.parquet"))

        start_time = time.time()

        try:
            for p_file in epoch_files:
                if stop_event.is_set() or shared_state['positions_searched'] >= shared_state['max_positions']:
                    break
                try:
                    pf = pq.ParquetFile(p_file)
                    for batch in pf.iter_batches(batch_size=128, columns=["fen"]):
                        if stop_event.is_set() or shared_state['positions_searched'] >= shared_state['max_positions']:
                            break

                        fen_list = batch.column("fen").to_pylist()

                        for fen in fen_list:
                            if stop_event.is_set() or shared_state['positions_searched'] >= shared_state['max_positions']:
                                break

                            if shared_state["needs_swap"]:
                                del searcher
                                gc.collect()
                                searcher = _build(searches_per_pos)
                                shared_state["needs_swap"] = False
                                worker_log.info(f"Hot-swapped to new TorchScript model at step {shared_state['train_steps']}.")

                            try:
                                state = env.get_state_from_fen(fen)
                                legal_uci = env.get_legal_moves(state)
                                if not legal_uci:
                                    continue

                                N = random.randint(min_budget, max_budget) if max_budget > min_budget else max_budget
                                ckpts = select_checkpoints(N, stockfish_k, strategy)

                                traj_moves_uci, traj_policies, action_probs, mcts_value = searcher.search_trajectory(
                                    state, N, ckpts, 1.0
                                )

                                traj_qualities = []
                                for m_uci in traj_moves_uci:
                                    q = evaluate_search_quality(sf_engine, fen, m_uci, depth=sf_depth) if sf_engine else float(mcts_value)
                                    traj_qualities.append(q)

                                v_ref = evaluate_position_value(sf_engine, fen, depth=sf_depth) if sf_engine else float(mcts_value)

                                L = len(legal_uci)
                                legal_indices = [env.move_to_idx.get(u, -1) for u in legal_uci if env.move_to_idx.get(u, -1) != -1]
                                legal_moves = np.zeros(MAX_LEGAL_MOVES, dtype=np.int64)
                                padding_mask = np.ones(MAX_LEGAL_MOVES, dtype=bool)
                                legal_moves[:len(legal_indices)] = legal_indices
                                padding_mask[:len(legal_indices)] = False

                                traj_move_slots = []
                                uci_to_slot = {u: i for i, u in enumerate(legal_uci)}
                                for m_uci in traj_moves_uci:
                                    slot = uci_to_slot.get(m_uci, 0)
                                    traj_move_slots.append(slot)

                                candidate_qualities = {}
                                raw_mcts_policy_slots = np.zeros(MAX_LEGAL_MOVES, dtype=np.float32)
                                for i, uci in enumerate(legal_uci):
                                    aidx = env.move_to_idx.get(uci, -1)
                                    if aidx != -1:
                                        p_val = action_probs[aidx]
                                        raw_mcts_policy_slots[i] = p_val
                                        if p_val > 0.0:
                                            q_cand = evaluate_search_quality(sf_engine, fen, uci, depth=sf_depth) if sf_engine else float(mcts_value)
                                            candidate_qualities[i] = q_cand

                                q_weight = search_learn_cfg.get("stockfish_quality_weight", 2.0)
                                validated_policy = synthesize_validated_target_policy(
                                    raw_mcts_policy_slots,
                                    candidate_qualities,
                                    beta=q_weight
                                )

                                encoded_state = env.get_encoded_state(state)

                                buffer.push_trajectory(
                                    state=encoded_state,
                                    legal_moves=legal_moves,
                                    padding_mask=padding_mask,
                                    search_budget=float(N),
                                    traj_moves=traj_move_slots,
                                    traj_qualities=traj_qualities,
                                    value=v_ref,
                                    priority=1.0,
                                    policy=validated_policy,
                                )

                                shared_state["positions_searched"] += 1

                                if shared_state["positions_searched"] % 100 == 0:
                                    speed = shared_state["positions_searched"] / max(1, (time.time() - start_time))
                                    initial_q = traj_qualities[0] if traj_qualities else 0.0
                                    final_q = traj_qualities[-1] if traj_qualities else 0.0
                                    worker_log.info(
                                        f"Searched {shared_state['positions_searched']}/{shared_state['max_positions']} | "
                                        f"Speed: {speed:.1f} pos/s | N={N} (K={len(ckpts)}) | "
                                        f"q(N_1)={initial_q:.2f} -> q(N_K)={final_q:.2f} (Δ={final_q - initial_q:+.2f})"
                                    )

                            except Exception as e:
                                worker_log.warning(f"Failed to process FEN {fen}: {e}")
                except Exception as e:
                    worker_log.error(f"Error reading {p_file}: {e}")
        finally:
            if sf_engine:
                try:
                    sf_engine.quit()
                except Exception:
                    pass

        worker_log.info("Finished all positions. Waiting for TrainWorker to complete target epochs...")
        shared_state["search_finished"] = True

    def train_worker():
        worker_log = logging.getLogger("TrainWorker")
        worker_log.info("Started.")

        target_epochs = sl_mcts_cfg.get("epochs", 7)

        while not stop_event.is_set():
            buf_len = buffer.__len__()
            if buf_len >= buffer.batch_size:
                max_allowed_steps = (shared_state["positions_searched"] * target_epochs) / float(buffer.batch_size)

                if shared_state["train_steps"] < max_allowed_steps:
                    try:
                        metrics = trainer.train_step(buffer)
                        trainer._sl.step_scheduler()
                        shared_state["train_steps"] += 1
                        step = shared_state["train_steps"]

                        if step % 5 == 0 or step == 1:
                            pos = shared_state["positions_searched"]
                            max_pos = shared_state["max_positions"]
                            elapsed = time.time() - shared_state["start_time"]

                            eta_str = "N/A"
                            if pos > 0:
                                speed = pos / elapsed
                                rem_pos = max_pos - pos
                                eta_sec = int(rem_pos / speed) if speed > 0 else 0
                                hrs = eta_sec // 3600
                                mins = (eta_sec % 3600) // 60
                                secs = eta_sec % 60
                                eta_str = f"{hrs:02d}h{mins:02d}m" if hrs > 0 else f"{mins:02d}m{secs:02d}s"

                            pct = (pos / max_pos) * 100 if max_pos > 0 else 0

                            current_lr = trainer._sl.optimizer.param_groups[0]['lr']
                            worker_log.info(f"Step {step} | Loss: {metrics.get('loss/total', 0):.4f} | "
                                            f"Policy: {metrics.get('loss/policy', 0):.4f} | "
                                            f"Top1: {metrics.get('policy/top1', 0):.3f} | "
                                            f"LR: {current_lr:.2e} | "
                                            f"Search: {pct:.1f}% ({pos}/{max_pos}) | ETA: {eta_str}")
                            logger.log_step(extra={**metrics, "async/train_step": step, "train/lr": current_lr})

                        if step % shared_state["export_interval"] == 0:
                            ts_path_new = ckpt_dir / f"async_epoch_{step}.torchscript.pt"
                            export_torchscript(model, ts_path_new)
                            shared_state["latest_ts"] = str(ts_path_new.absolute())
                            shared_state["needs_swap"] = True
                            worker_log.info(f"Exported new model snapshot (Step {step}) for SearchWorker.")
                    except Exception as e:
                        worker_log.error(f"Training step failed: {e}")
                        time.sleep(1)
                else:
                    if shared_state.get("search_finished", False):
                        worker_log.info(f"Finished all {target_epochs} target epochs. Stopping.")
                        stop_event.set()
                        break
                    time.sleep(0.1)
            else:
                if shared_state.get("search_finished", False):
                    worker_log.info("Search finished but not enough data for a batch. Stopping.")
                    stop_event.set()
                    break
                time.sleep(0.5)

        worker_log.info(f"Stopped. Total Train Steps: {shared_state['train_steps']}")

    t_search = threading.Thread(target=search_worker, name="SearchThread")
    t_train = threading.Thread(target=train_worker, name="TrainThread")

    t_search.start()
    t_train.start()

    try:
        t_search.join()
        t_train.join()
    except KeyboardInterrupt:
        print("Interrupted by user. Shutting down threads...")
        stop_event.set()
        t_search.join()
        t_train.join()

    log.info("Async SL-MCTS Completed!")
