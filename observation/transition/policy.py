"""
Capacity Utilization Policy.
Encapsulates the mathematical research logic for transitioning between SL and RL based on the Architecture-Centric framework.
"""
from typing import Dict, Tuple

class CapacityUtilizationPolicy:
    def __init__(self, target_cu: float, target_mrr: float, stopping_patience: int, stopping_delta: float):
        self.target_cu = target_cu
        self.target_mrr = target_mrr
        self.stopping_patience = stopping_patience
        self.stopping_delta = stopping_delta

        self.best_rl_score = -float('inf')
        self.consecutive_stalls = 0

    def is_sl_complete(self, model_score: float, ceiling_score: float, baseline_score: float = 0.5) -> Tuple[bool, float]:
        """
        Evaluates the Capacity Utilization (CU).
        Returns (is_complete, current_cu).
        """
        denom = ceiling_score - baseline_score
        if denom > 0:
            current_cu = (model_score - baseline_score) / denom
        else:
            current_cu = 0.0

        return current_cu >= self.target_cu, current_cu

    def is_rl_complete(self, current_rl_score: float, sl_score: float, ceiling_score: float, baseline_score: float = 0.5) -> Tuple[bool, str, Dict[str, float]]:
        """
        Evaluates the Margin Recovery Ratio (MRR) and plateau detection.
        Returns (is_complete, stop_reason, metrics).
        """
        margin = ceiling_score - sl_score
        if margin > 0:
            mrr = (current_rl_score - sl_score) / margin
        else:
            mrr = 0.0

        available_margin = margin


        if current_rl_score > self.best_rl_score + self.stopping_delta:
            self.best_rl_score = current_rl_score
            self.consecutive_stalls = 0
        else:
            self.consecutive_stalls += 1
            if current_rl_score > self.best_rl_score:
                self.best_rl_score = current_rl_score

        metrics = {
            "transition/mrr": mrr,
            "transition/available_margin": available_margin,
            "transition/current_score": current_rl_score,
            "transition/best_score": self.best_rl_score,
            "transition/consecutive_stalls": self.consecutive_stalls
        }


        target_reached = mrr >= self.target_mrr
        plateau_detected = self.consecutive_stalls >= self.stopping_patience

        stop_reason = ""
        is_complete = False

        if target_reached and plateau_detected:
            is_complete = True
            stop_reason = "Target reached + Plateau detected"
        elif target_reached:
            stop_reason = f"Target reached ({mrr:.1%}), but continuing due to ongoing improvements."
        elif plateau_detected:
            stop_reason = f"Plateau detected ({self.consecutive_stalls} stalls), but target MRR ({self.target_mrr:.1%}) not reached."

        return is_complete, stop_reason, metrics
