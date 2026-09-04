"""
RLTrainer — reinforcement learning training loop.

Wraps SLTrainer to provide the RL-specific interface expected by run.py:

    trainer.train_step(buffer)        -> dict of metrics
    trainer.save_and_export(step, ...) -> (ckpt_path, ts_path)
    trainer.global_step               -> int

Re-uses all SL infrastructure (optimizer, loss plugin, scheduler,
checkpointing, TorchScript export) without duplication.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
from omegaconf import DictConfig

from model.sl.trainer import SLTrainer, export_torchscript
from model.base_state import Context, Result

log = logging.getLogger(__name__)


class RLTrainer:
    """
    RL training loop built on top of SLTrainer.

    Args:
        model  : ResNetPolicyValue instance, already moved to device
        cfg    : full resolved Hydra DictConfig
        device : 'cuda' or 'cpu'
    """

    def __init__(self, model: nn.Module, cfg: DictConfig, device: str) -> None:
        self._sl = SLTrainer(model=model, cfg=cfg, device=device)
        self.model  = model
        self.device = device
        self.cfg    = cfg


    @property
    def global_step(self) -> int:
        return self._sl.global_step

    @property
    def loss_fn(self):
        return self._sl.loss_fn


    def train_step(self, buffer) -> Dict[str, float]:
        """
        Sample one mini-batch from the ring buffer and run one gradient step.

        Args:
            buffer: ActiveRingBuffer — must have at least batch_size samples.

        Returns:
            Dict of loss metrics prefixed with 'train.'
        """
        self.model.train()

        batch = buffer.sample_batch(device=self.device)
        if len(batch) == 9:
            states, legal_moves, padding_mask, search_budgets, policies, values, traj_moves, traj_qualities, traj_mask = batch
        elif len(batch) == 8:
            states, legal_moves, padding_mask, search_budgets, policies, values, traj_moves, traj_qualities = batch
            traj_mask = None
        elif len(batch) == 6:
            states, legal_moves, padding_mask, search_budgets, policies, values = batch
            traj_moves = None
            traj_qualities = None
            traj_mask = None
        else:
            states, legal_moves, padding_mask, policies, values = batch
            search_budgets = None
            traj_moves = None
            traj_qualities = None
            traj_mask = None

        self._sl.optimizer.zero_grad(set_to_none=True)

        policy_logits, value_pred, rep_metrics = self.model(
            states, legal_moves, padding_mask, search_budget=search_budgets, return_metrics=True
        )

        ctx = Context(
            state=None,
            model=self.model,
            step=self._sl.global_step,
            extra={
                "refined_logits":    policy_logits,
                "policy_opt_target": policies,
                "value_pred":        value_pred,
                "value_target":      values,
                "padding_mask":      padding_mask,
                "search_budget":     search_budgets,
                "traj_moves":        traj_moves,
                "traj_qualities":    traj_qualities,
                "traj_mask":         traj_mask,
            },
        )
        result: Result = self._sl.loss_fn.execute(ctx)
        total_loss: torch.Tensor = result.value

        total_loss.backward()

        car_grad = 0.0
        if hasattr(self.model, "interactor"):
            c_grads = [p.grad.norm(2.0).item() for p in self.model.interactor.parameters() if p.grad is not None]
            if c_grads:
                car_grad = (sum(g**2 for g in c_grads)) ** 0.5

        board_enc_grad = 0.0
        if hasattr(self.model, "board_encoder"):
            b_grads = [p.grad.norm(2.0).item() for p in self.model.board_encoder.parameters() if p.grad is not None]
            if b_grads:
                board_enc_grad = (sum(g**2 for g in b_grads)) ** 0.5

        move_enc_grad = 0.0
        if hasattr(self.model, "move_encoder"):
            m_grads = [p.grad.norm(2.0).item() for p in self.model.move_encoder.parameters() if p.grad is not None]
            if m_grads:
                move_enc_grad = (sum(g**2 for g in m_grads)) ** 0.5

        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), max_norm=self._sl.max_grad_norm
        )

        self._sl.optimizer.step()
        self._sl.global_step += 1

        loss_meta = result.meta or {}

        step_metrics = {
            "grad/total": grad_norm.item(),
            "grad/interactor": car_grad,
            "grad/board_encoder": board_enc_grad,
            "grad/move_encoder": move_enc_grad,
        }
        if loss_meta:
            for k, v in loss_meta.items():
                val = v.mean().item() if isinstance(v, torch.Tensor) else float(v)
                step_metrics[k] = val

        if rep_metrics:
            for k, v in rep_metrics.items():
                if k not in ("logits",):
                    val = v.mean().item() if isinstance(v, torch.Tensor) else float(v)
                    step_metrics[f"metrics/{k}"] = val

        return step_metrics


    def save_and_export(
        self,
        step: int,
        checkpoint_dir: str,
        metadata: dict | None = None
    ) -> Tuple[Path, Path]:
        """
        Save a .pt checkpoint and export a TorchScript model.

        Returns:
            (ckpt_path, torchscript_path)
        """
        ckpt_dir = Path(checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        ckpt_path = ckpt_dir / f"rl_step_{step:06d}.pt"
        self._sl.save_checkpoint(ckpt_path, metadata=metadata)

        ts_path = ckpt_dir / f"rl_step_{step:06d}.torchscript.pt"
        export_torchscript(self.model, ts_path)
        self.model.to(self.device)  

        return ckpt_path, ts_path
