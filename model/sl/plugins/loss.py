import math
import torch
import torch.nn.functional as F
from omegaconf import DictConfig

from model.base_state import Context, Result
from model.base_state import Plugin

class SearchTrajectoryCARLoss(Plugin):
    """
    Search-Trajectory CAR Loss (Search-Oriented CAR Learning).

    Optimizes CAR representations conditioned on search budget N using credit assignment
    over downstream MCTS trajectory decisions evaluated by Stockfish.

    Stockfish serves strictly as a correctness/quality evaluator q(N_k) in [-1, 1],
    not as a direct policy imitation teacher.

    Objectives:
        1. Search Loss (Credit Assignment):
           L_search = - (1/K) * sum_k [ A_norm(N_k) * clip(log pi(a(N_k) | s, N)) ]
           with per-batch z-score normalized advantages and log-prob clamping.
        2. Value Loss:
           L_value = MSE(V(s, N), v_reference)
        3. Entropy Bonus:
           - lambda_entropy * H(pi) - lambda_floor * max(0, H_target - H(pi))

    Stability features (vs vanilla REINFORCE):
        - Value-function baseline: A = q(N_k) - V(s).detach()
        - Per-batch z-score normalization of advantages
        - Advantage clipping to [-max_adv, max_adv]
        - Log-probability clamping (floor at log(min_prob))
        - Adaptive entropy floor penalty when H(pi) < target
    """
    def __init__(
        self,
        search_weight: float = 0.25,
        value_weight: float = 1.0,
        entropy_weight: float = 0.1,
        entropy_floor_weight: float = 0.05,
        target_entropy: float = 2.0,
        label_smoothing: float = 0.0,
        policy_weight: float = 1.0,
        baseline_type: str = "value",
        max_advantage: float = 3.0,
        min_log_prob: float = -4.6,
        base_weight: float = 0.0,
        residual_l2_weight: float = 0.0,
        residual_l1_weight: float = 0.0,
        residual_smooth_l1_weight: float = 0.0,
        residual_smooth_l1_beta: float = 0.0,
        surprise_l2_weight: float = 0.0,
        dual_weight: float = 1.0,
    ):
        self.search_weight = search_weight
        self.value_weight = value_weight
        self.entropy_weight = entropy_weight
        self.entropy_floor_weight = entropy_floor_weight
        self.target_entropy = target_entropy
        self.label_smoothing = label_smoothing
        self.policy_weight = policy_weight
        self.baseline_type = baseline_type
        self.max_advantage = max_advantage
        self.min_log_prob = min_log_prob
        self._last_metrics: dict = {}

    def configure(self, cfg: DictConfig) -> None:
        if cfg is None:
            return
        if hasattr(cfg, "search_weight"):
            self.search_weight = float(cfg.search_weight)
        elif hasattr(cfg, "policy_weight"):
            self.search_weight = float(cfg.policy_weight)
        if hasattr(cfg, "value_weight"):
            self.value_weight = float(cfg.value_weight)
        if hasattr(cfg, "entropy_weight"):
            self.entropy_weight = float(cfg.entropy_weight)
        if hasattr(cfg, "entropy_floor_weight"):
            self.entropy_floor_weight = float(cfg.entropy_floor_weight)
        if hasattr(cfg, "target_entropy"):
            self.target_entropy = float(cfg.target_entropy)
        if hasattr(cfg, "label_smoothing"):
            self.label_smoothing = float(cfg.label_smoothing)
        if hasattr(cfg, "baseline_type"):
            self.baseline_type = str(cfg.baseline_type)
        if hasattr(cfg, "max_advantage"):
            self.max_advantage = float(cfg.max_advantage)
        if hasattr(cfg, "min_log_prob"):
            self.min_log_prob = float(cfg.min_log_prob)

    def execute(self, context: Context) -> Result:
        logits = context.extra.get("refined_logits")
        if logits is None:
            logits = context.extra.get("logits")

        v_pred = context.extra["value_pred"]
        v_target = context.extra["value_target"]
        padding_mask = context.extra.get("padding_mask")

        device = v_pred.device

        traj_moves = context.extra.get("traj_moves")
        traj_qualities = context.extra.get("traj_qualities")
        traj_mask = context.extra.get("traj_mask")

        if traj_moves is not None and traj_qualities is not None:
            B, K = traj_qualities.shape
            if traj_mask is None:
                traj_mask = torch.ones_like(traj_qualities, dtype=torch.bool)

            log_p = F.log_softmax(logits.clamp(-1e4, 1e4), dim=1)

            L = logits.shape[1]
            safe_moves = traj_moves.clamp(0, L - 1)
            selected_log_p = log_p.gather(1, safe_moves)

            selected_log_p = selected_log_p.clamp(min=self.min_log_prob)

            if self.baseline_type == "value":
                baseline = v_pred.detach().expand(-1, K)
            else:
                valid_counts = traj_mask.sum(dim=1, keepdim=True).clamp(min=1.0)
                baseline = (traj_qualities * traj_mask.float()).sum(dim=1, keepdim=True) / valid_counts
                baseline = baseline.detach().expand(-1, K)

            raw_advantages = (traj_qualities - baseline) * traj_mask.float()

            adv_valid = raw_advantages[traj_mask]
            if adv_valid.numel() > 1:
                adv_mean = adv_valid.mean()
                adv_std = adv_valid.std().clamp(min=1e-8)
                advantages = ((raw_advantages - adv_mean) / adv_std) * traj_mask.float()
            else:
                adv_mean = torch.tensor(0.0, device=device)
                adv_std = torch.tensor(1.0, device=device)
                advantages = raw_advantages

            advantages = advantages.clamp(-self.max_advantage, self.max_advantage)

            valid_k = traj_mask.sum(dim=1).clamp(min=1.0)
            sample_search_loss = -(advantages.detach() * selected_log_p).sum(dim=1) / valid_k
            trajectory_search_loss = sample_search_loss.mean()

            p_target = context.extra.get("policy_opt_target")
            if p_target is not None and logits is not None:
                ce = -(p_target * log_p)
                ce = torch.nan_to_num(ce, nan=0.0, posinf=0.0, neginf=0.0)
                policy_ce = ce.sum(dim=1).mean()
                search_loss = trajectory_search_loss + policy_ce
            else:
                policy_ce = torch.tensor(0.0, device=device)
                search_loss = trajectory_search_loss

            mean_q = (traj_qualities * traj_mask.float()).sum() / traj_mask.sum().clamp(min=1.0)
            mean_raw_adv = (raw_advantages.abs()).sum() / traj_mask.sum().clamp(min=1.0)
            mean_norm_adv = (advantages.abs()).sum() / traj_mask.sum().clamp(min=1.0)
            policy_loss = search_loss
            kl = torch.tensor(0.0, device=device)
            target_entropy_val = torch.tensor(0.0, device=device)

        else:
            p_target = context.extra.get("policy_opt_target")
            if p_target is not None and self.label_smoothing > 0.0:
                if padding_mask is not None:
                    num_classes = (~padding_mask).sum(dim=1, keepdim=True).float().clamp(min=1.0)
                    p_target = (1.0 - self.label_smoothing) * p_target + self.label_smoothing / num_classes
                    p_target = p_target.masked_fill(padding_mask, 0.0)
                else:
                    num_classes = p_target.shape[1]
                    p_target = (1.0 - self.label_smoothing) * p_target + self.label_smoothing / num_classes

            if p_target is not None:
                ent = -(p_target * torch.log(p_target.clamp(min=1e-12)))
                ent = torch.nan_to_num(ent, nan=0.0, posinf=0.0, neginf=0.0)
                target_entropy_val = ent.sum(dim=1).mean()
            else:
                target_entropy_val = torch.tensor(0.0, device=device)

            if logits is not None and p_target is not None:
                log_p = F.log_softmax(logits.clamp(-1e4, 1e4), dim=1)
                ce = -(p_target * log_p)
                ce = torch.nan_to_num(ce, nan=0.0, posinf=0.0, neginf=0.0)
                policy_loss = ce.sum(dim=1).mean()
                kl = policy_loss - target_entropy_val
            else:
                policy_loss = torch.tensor(0.0, device=device)
                kl = torch.tensor(0.0, device=device)

            search_loss = policy_loss
            mean_q = torch.tensor(0.0, device=device)
            mean_raw_adv = torch.tensor(0.0, device=device)
            mean_norm_adv = torch.tensor(0.0, device=device)
            adv_mean = torch.tensor(0.0, device=device)
            adv_std = torch.tensor(1.0, device=device)

        value_loss = F.mse_loss(v_pred.view(-1), v_target.view(-1))
        value_mae = torch.abs(v_pred.view(-1) - v_target.view(-1)).mean()

        if logits is not None:
            probs = F.softmax(logits.clamp(-1e4, 1e4), dim=1)
            log_probs = F.log_softmax(logits.clamp(-1e4, 1e4), dim=1)
            prediction_entropy = -(probs * log_probs).sum(dim=1).mean()
        else:
            prediction_entropy = torch.tensor(0.0, device=device)

        entropy_bonus = self.entropy_weight * prediction_entropy

        entropy_gap = torch.clamp(self.target_entropy - prediction_entropy, min=0.0)
        entropy_floor_penalty = self.entropy_floor_weight * entropy_gap

        total_loss = (
            self.search_weight * search_loss
            + self.value_weight * value_loss
            - entropy_bonus
            + entropy_floor_penalty
        )

        p_target = context.extra.get("policy_opt_target")
        if p_target is not None and logits is not None:
            target_moves = p_target.argmax(dim=1)
            pred_moves = logits.argmax(dim=1)
            top1 = (pred_moves == target_moves).float().mean()
            top3 = (logits.topk(min(3, logits.size(1)), dim=1)[1] == target_moves.unsqueeze(1)).any(dim=1).float().mean()
            top5 = (logits.topk(min(5, logits.size(1)), dim=1)[1] == target_moves.unsqueeze(1)).any(dim=1).float().mean()
        else:
            top1 = torch.tensor(0.0, device=device)
            top3 = torch.tensor(0.0, device=device)
            top5 = torch.tensor(0.0, device=device)

        self._last_metrics = {
            "loss/total": total_loss.item(),
            "loss/policy": policy_loss.item(),
            "loss/search_loss": search_loss.item(),
            "loss/value_loss": value_loss.item(),
            "policy/top1": top1.item(),
            "policy/top3": top3.item(),
            "policy/top5": top5.item(),
            "entropy/prediction": prediction_entropy.item(),
            "entropy/bonus": entropy_bonus.item(),
            "entropy/floor_penalty": entropy_floor_penalty.item(),
            "entropy/gap": entropy_gap.item(),
            "value/mae": value_mae.item(),
        }

        if traj_moves is not None and traj_qualities is not None:
            self._last_metrics.update({
                "search/mean_q": mean_q.item() if isinstance(mean_q, torch.Tensor) else float(mean_q),
                "search/mean_abs_raw_advantage": mean_raw_adv.item() if isinstance(mean_raw_adv, torch.Tensor) else float(mean_raw_adv),
                "search/mean_abs_norm_advantage": mean_norm_adv.item() if isinstance(mean_norm_adv, torch.Tensor) else float(mean_norm_adv),
                "search/advantage_mean": adv_mean.item() if isinstance(adv_mean, torch.Tensor) else float(adv_mean),
                "search/advantage_std": adv_std.item() if isinstance(adv_std, torch.Tensor) else float(adv_std),
            })
        else:
            self._last_metrics.update({
                "entropy/target": target_entropy_val.item() if isinstance(target_entropy_val, torch.Tensor) else float(target_entropy_val),
                "entropy/kl": kl.item(),
            })

        return Result(value=total_loss, meta=self._last_metrics.copy())

    def metrics(self) -> dict:
        return self._last_metrics


SearchOrientedCARLoss = SearchTrajectoryCARLoss
DualLogitSLLoss = SearchTrajectoryCARLoss
