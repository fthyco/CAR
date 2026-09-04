"""
Transition Controller.
Manages orchestration, state persistence, and MLflow logging for the Architecture-Centric Bootstrapping Framework.
"""
import logging
import time
import mlflow

from observation.transition.policy import CapacityUtilizationPolicy

log = logging.getLogger(__name__)

class TransitionController:
    def __init__(self, target_cu: float, target_mrr: float, stopping_patience: int, stopping_delta: float, brm_model_path: str = "", baseline_depth: int = 3, baseline_elo: int | None = None, ceiling_score: float | None = None):
        self.policy = CapacityUtilizationPolicy(
            target_cu=target_cu, 
            target_mrr=target_mrr, 
            stopping_patience=stopping_patience, 
            stopping_delta=stopping_delta
        )

        self.brm_model_path = brm_model_path
        self.baseline_depth = baseline_depth
        self.baseline_elo = baseline_elo
        self.ceiling_score = ceiling_score

        self.sl_score = None
        self.current_cu = 0.0

        self.transition_timestamp = None
        self.stale_iterations = 0
        self.logger_step = 0

        if self.ceiling_score is None:
            self._compute_ceiling_score()

        log.info(f"[TransitionController] Initialized: Target CU={target_cu:.2%}, Target MRR={target_mrr:.2%}")

    def _compute_ceiling_score(self):
        log.info(f"[TransitionController] No ceiling score provided. Computing from BRM: {self.brm_model_path}")
        import os
        from observation.evaluation.stockfish import evaluate_vs_stockfish

        if not self.brm_model_path or not os.path.exists(self.brm_model_path):
            log.info(f"[TransitionController] BRM model path not specified ({self.brm_model_path}). Using standard ceiling score 1.0")
            self.ceiling_score = 1.0
            return

        metrics = evaluate_vs_stockfish(
            model_path=self.brm_model_path,
            engine_path="stockfish",
            depth=None if self.baseline_elo is not None else self.baseline_depth,
            num_games=40,
            searches=100,
            elo=self.baseline_elo
        )
        self.ceiling_score = metrics.get("score", 1.0)
        log.info(f"[TransitionController] Computed Architecture Ceiling Score: {self.ceiling_score:.3f}")

    def update_sl(self, model_score: float) -> bool:
        """
        Updates SL progress and checks if SL should terminate based on Capacity Utilization.
        """
        is_complete, current_cu = self.policy.is_sl_complete(model_score, self.ceiling_score, baseline_score=0.5)
        self.current_cu = current_cu
        self.sl_score = model_score

        mlflow.log_metric("transition/cu", current_cu)

        if is_complete:
            log.info(f"[TransitionController] Target CU reached ({current_cu:.2%} >= {self.policy.target_cu:.2%}).")

        return is_complete

    def finalize_sl(self, final_sl_score: float):
        """
        Called when SL formally terminates. Locks state and prints summary.
        """
        self.sl_score = final_sl_score
        _, self.current_cu = self.policy.is_sl_complete(final_sl_score, self.ceiling_score, baseline_score=0.5)
        self.transition_timestamp = time.time()

        available_margin = max(0.0, self.ceiling_score - self.sl_score)

        summary = (
            "\n" + "="*40 + "\n"
            "========== SL → RL Transition ==========\n"
            f"Ceiling Score (BRM)    : {self.ceiling_score:.3f}\n"
            f"SL Score               : {self.sl_score:.3f}\n"
            f"Capacity Utilization   : {self.current_cu:.1%}\n"
            f"Available Margin (RL)  : {available_margin:.3f}\n"
            + "="*40
        )
        log.info(summary)

        mlflow.log_param("transition.sl_score", self.sl_score)
        mlflow.log_param("transition.cu", self.current_cu)
        mlflow.log_param("transition.available_margin", available_margin)

    def update_rl(self, current_rl_score: float) -> bool:
        """
        Updates RL progress using MRR. Returns True if RL should terminate.
        """
        if self.sl_score is None:
            log.warning("[TransitionController] SL score is missing during RL. MRR cannot be computed accurately.")
            self.sl_score = current_rl_score

        is_complete, stop_reason, metrics = self.policy.is_rl_complete(current_rl_score, self.sl_score, self.ceiling_score, baseline_score=0.5)

        for k, v in metrics.items():
            mlflow.log_metric(k, v)

        if stop_reason:
            log.info(f"[TransitionController] RL Status: {stop_reason}")

        if is_complete:
            summary = (
                "\n" + "="*40 + "\n"
                "========== RL Summary ==========\n"
                f"Final Score            : {current_rl_score:.3f}\n"
                f"Margin Recovery (MRR)  : {metrics['transition/mrr']:.1%}\n"
                f"Stopped Because        : {stop_reason}\n"
                + "="*40
            )
            log.info(summary)

        return is_complete

    def get_metadata(self) -> dict:
        """
        Extracts rich checkpoint metadata.
        """
        return {
            "ceiling_score": self.ceiling_score,
            "brm_model_path": self.brm_model_path,
            "baseline_depth": self.baseline_depth,
            "baseline_elo": self.baseline_elo,
            "sl_score": self.sl_score,
            "capacity_utilization": self.current_cu,
            "transition_target_cu": self.policy.target_cu,
            "transition_timestamp": self.transition_timestamp,
            "best_rl_score": self.policy.best_rl_score,
            "consecutive_stalls": self.policy.consecutive_stalls,
            "stale_iterations": self.stale_iterations,
            "logger_step": self.logger_step,
        }

    def load_metadata(self, metadata: dict):
        """
        Restores state from rich checkpoint metadata.
        """
        if metadata:
            loaded_baseline_depth = metadata.get("baseline_depth", self.baseline_depth)
            loaded_baseline_elo = metadata.get("baseline_elo", self.baseline_elo)

            if loaded_baseline_depth != self.baseline_depth or loaded_baseline_elo != self.baseline_elo:
                log.info(f"[TransitionController] Baseline config changed. Depth: {loaded_baseline_depth}->{self.baseline_depth}, ELO: {loaded_baseline_elo}->{self.baseline_elo}. Recomputing Ceiling Score...")
                self.ceiling_score = None
                self._compute_ceiling_score()
            else:
                self.ceiling_score = metadata.get("ceiling_score", self.ceiling_score)
                self.current_cu = metadata.get("capacity_utilization", self.current_cu)
                self.brm_model_path = metadata.get("brm_model_path", self.brm_model_path)
                self.baseline_depth = metadata.get("baseline_depth", self.baseline_depth)
                self.baseline_elo = metadata.get("baseline_elo", self.baseline_elo)
                self.transition_timestamp = metadata.get("transition_timestamp", self.transition_timestamp)
            self.sl_score = metadata.get("sl_score", self.sl_score)

            if "best_rl_score" in metadata:
                self.policy.best_rl_score = metadata["best_rl_score"]
            if "consecutive_stalls" in metadata:
                self.policy.consecutive_stalls = metadata["consecutive_stalls"]
            self.stale_iterations = metadata.get("stale_iterations", 0)
            self.logger_step = metadata.get("logger_step", 0)
            sl_s_str = f"{self.sl_score:.3f}" if self.sl_score is not None else "N/A"
            best_rl_str = f"{self.policy.best_rl_score:.3f}" if self.policy.best_rl_score is not None else "N/A"
            ceil_str = f"{self.ceiling_score:.3f}" if self.ceiling_score is not None else "N/A"
            log.info(
                f"[TransitionController] State restored from metadata: "
                f"Ceiling={ceil_str}, SL={sl_s_str}, "
                f"best_rl={best_rl_str}, stalls={self.policy.consecutive_stalls}, "
                f"stale_iter={self.stale_iterations}, logger_step={self.logger_step}"
            )
