"""
SLTrainer — supervised learning training loop.

Responsible for:
  - One full epoch over an EncodedDataset DataLoader
  - Computing policy + value loss via the loss plugin (swappable)
  - Gradient step with gradient clipping
  - Per-step and per-epoch metric collection
  - Checkpoint save / load
  - TorchScript export for C++ MCTS consumption (Phase 2 handoff)

Optimizer and lr_schedule are built directly from cfg values rather than
Hydra-instantiated wrappers — keeps the trainer self-contained and avoids
another layer of indirection for objects that take trainable_params at
construction time.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional

import hydra
import torch
import torch.nn as nn
from omegaconf import DictConfig

import random
import numpy as np

from model.base_state import Context, Result

log = logging.getLogger(__name__)


def export_torchscript(model: nn.Module, path: str | Path, device: str = "cpu") -> Path:
    """
    Trace the model to TorchScript on CPU and save to disk.
    Preserves the model's original training device and mode.

    Returns the saved path.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    was_training = model.training
    orig_device = next(model.parameters()).device
    model.eval().cpu()

    class RLWrapper(nn.Module):
        def __init__(self, core):
            super().__init__()
            self.core = core

        def forward(self, state, legal_moves, padding_mask, search_budget=None):
            opt_logits, value, _ = self.core(
                state, legal_moves, padding_mask,
                elo=None, search_budget=search_budget, return_metrics=False
            )
            return opt_logits, value

    wrapper = RLWrapper(model)

    try:
        with torch.no_grad():
            dummy_state = torch.zeros(1, 18, 8, 8)
            dummy_legal = torch.zeros(1, 256, dtype=torch.long)
            dummy_mask = torch.zeros(1, 256, dtype=torch.bool)
            dummy_budget = torch.full((1, 1), 100.0, dtype=torch.float32)
            scripted = torch.jit.trace(wrapper, (dummy_state, dummy_legal, dummy_mask, dummy_budget))

        torch.jit.save(scripted, str(path))
        log.info(f"TorchScript exported → {path}")
    finally:
        if was_training:
            model.train()
        model.to(orig_device)

    return path


class SLTrainer:
    """
    Runs the supervised learning training loop.

    Args:
        model  : ResNetPolicyValue instance, already moved to device
        cfg    : full resolved Hydra DictConfig (sl_config.yaml)
        device : 'cuda' or 'cpu'
    """

    def __init__(self, model: nn.Module, cfg: DictConfig, device: str):
        self.model  = model
        self.cfg    = cfg
        self.device = device


        opt_cfg  = cfg.training.optimizer
        opt_name = opt_cfg.get("optimizer_name", cfg.training.get("optimizer_name", "adamw"))

        mode = cfg.get("mode", "sl")
        if mode == "sl_mcts":
            sl_lr = cfg.sl_mcts.get("lr", opt_cfg.get("lr", 3e-4)) if hasattr(cfg, "sl_mcts") else opt_cfg.get("lr", 3e-4)
        elif mode in ("rl", "rl_train", "auto"):
            sl_lr = cfg.rl.get("lr", opt_cfg.get("lr", 3e-4)) if hasattr(cfg, "rl") else opt_cfg.get("lr", 3e-4)
        else:
            sl_lr = cfg.sl.get("lr", opt_cfg.get("lr", 3e-4)) if hasattr(cfg, "sl") else opt_cfg.get("lr", 3e-4)

        freeze = cfg.training.get("freeze_backbone", False)
        if freeze:
            import logging
            import omegaconf
            log = logging.getLogger(__name__)

            if isinstance(freeze, (list, omegaconf.listconfig.ListConfig)):
                unfrozen_modules = list(freeze)
            elif isinstance(freeze, str):
                unfrozen_modules = freeze.split(",")
            else:
                unfrozen_modules = ["policy_head"]

            log.info(f"FREEZING BACKBONE: Only {unfrozen_modules} will be trained.")
            for name, param in model.named_parameters():
                param.requires_grad = any(m in name for m in unfrozen_modules)

        trainable_params = filter(lambda p: p.requires_grad, model.parameters())

        if opt_name == "sgd":
            self.optimizer = torch.optim.SGD(
                trainable_params,
                lr           = sl_lr,
                momentum     = opt_cfg.get("momentum", 0.9),
                nesterov     = opt_cfg.get("nesterov", True),
                weight_decay = opt_cfg.get("weight_decay", 0.0),
            )
        else:
            self.optimizer = torch.optim.AdamW(
                trainable_params,
                lr           = sl_lr,
                weight_decay = opt_cfg.get("weight_decay", 1e-4),
            )


        sched_cfg = cfg.training.lr_schedule
        if mode == "sl_mcts":
            epochs = cfg.sl_mcts.get("epochs", 10) if hasattr(cfg, "sl_mcts") else 10
            self.max_grad_norm = cfg.sl_mcts.get("max_grad_norm", 5.0) if hasattr(cfg, "sl_mcts") else 5.0
            total_pos = cfg.sl_mcts.get("num_positions", 2000)
            bs = cfg.sl_mcts.get("batch_size", 128)
            sl_T_max = int((total_pos * epochs) / float(bs))
        elif mode in ("rl", "rl_train", "auto"):
            epochs = cfg.rl.get("num_iterations", 15) if hasattr(cfg, "rl") else 15
            self.max_grad_norm = cfg.rl.get("max_grad_norm", 5.0) if hasattr(cfg, "rl") else 5.0
            sl_T_max = 5000
        else:
            epochs = cfg.sl.get("epochs", 10) if hasattr(cfg, "sl") else 10
            self.max_grad_norm = cfg.sl.get("max_grad_norm", 5.0) if hasattr(cfg, "sl") else 5.0
            sl_T_max = epochs

        is_cosine = (sched_cfg.get("name", "cosine") == "cosine") if sched_cfg is not None else False
        self.scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max   = max(1, sched_cfg.get("T_max", sl_T_max)),
                eta_min = float(sched_cfg.get("eta_min", 1e-5)),
            ) if is_cosine else None
        )


        self.loss_fn = hydra.utils.instantiate(cfg.training.loss)
        self.loss_fn.configure(cfg.training.loss)

        self.global_step   = 0
        self._epoch_metrics: Dict[str, float] = {}


    def _compute_metrics(self, state, logits_opt, logits_beh, policy_opt_target, policy_beh_target, value_pred, value_target, elo, loss_meta, grad_norms=None, cos_sims=None, rep_metrics=None):
        import torch
        from collections import defaultdict
        sums = defaultdict(float)
        counts = defaultdict(float)

        def add(k, sum_val, count=1):
            sums[k] += sum_val
            counts[k] += count

        bs = state.shape[0]


        for k, v in loss_meta.items():
            if isinstance(v, (int, float)):
                add(k, v * bs, bs)
            elif hasattr(v, 'item'):
                add(k, v.item() * bs, bs)

        with torch.no_grad():
            add("value/mae", (value_pred - value_target).abs().sum().item(), bs)
            if rep_metrics:
                for k, v in rep_metrics.items():
                    if isinstance(v, torch.Tensor):
                        val = v.mean().item()
                    elif isinstance(v, (int, float)):
                        val = float(v)
                    else:
                        continue
                    add(f"metrics/{k}", val, 1)

        if grad_norms:
            add("grad/total",       grad_norms.get("grad_norm", 0.0), 1)
            add("grad/policy_head", grad_norms.get("grad_norm_policy_head", 0.0), 1)
            add("grad/value_head",  grad_norms.get("grad_norm_val", 0.0), 1)

        return sums, counts

    def train_epoch(self, loader, log_every: int = 50, save_every_n_steps: int = 1000) -> Dict[str, float]:
        from collections import defaultdict
        import torch.nn.functional as F

        self.model.train()
        epoch_sums = defaultdict(float)
        epoch_counts = defaultdict(float)
        n_batches = 0

        import time
        epoch_start_time = time.time()
        total_batches = len(loader) if hasattr(loader, '__len__') else 0

        for state, legal_moves, padding_mask, policy_opt_target, policy_beh_target, elo, value_target in loader:
            state             = state.to(self.device)
            legal_moves       = legal_moves.to(self.device)
            padding_mask      = padding_mask.to(self.device)
            policy_opt_target = policy_opt_target.to(self.device)
            policy_beh_target = policy_beh_target.to(self.device)
            elo               = elo.to(self.device)
            value_target      = value_target.to(self.device)

            self.optimizer.zero_grad(set_to_none=True)

            logits_opt, value_pred, rep_metrics = self.model(state, legal_moves, padding_mask, elo=elo, return_metrics=True)
            logits_beh = None

            ctx = Context(
                state=None,
                model=self.model,
                step=self.global_step,
                extra={
                    "refined_logits": logits_opt,
                    "policy_opt_target": policy_opt_target,
                    "value_pred":        value_pred,
                    "value_target":      value_target,
                    "padding_mask":      padding_mask,
                },
            )
            result: Result = self.loss_fn.execute(ctx)
            total_loss: torch.Tensor = result.value
            loss_meta = self.loss_fn.metrics()

            raw_opt = result.meta.get("_raw_opt")
            raw_beh = result.meta.get("_raw_beh")

            cos_sims = {"overall": 0.0, "layers": {}}
            has_backbone = hasattr(self.model, 'board_encoder') or hasattr(self.model, 'backbone') or (hasattr(self.model, 'stem') and hasattr(self.model, 'blocks'))
            if raw_opt is not None and raw_beh is not None and raw_opt.requires_grad and raw_beh.requires_grad and has_backbone:
                try:
                    shared_named_params = []
                    shared_params = []
                    for comp in ['board_encoder', 'move_encoder', 'interactor']:
                        if hasattr(self.model, comp):
                            for name, p in getattr(self.model, comp).named_parameters():
                                shared_named_params.append((f"{comp}.{name}", p))
                                shared_params.append(p)

                    if shared_params:


                        grads_opt = torch.autograd.grad(
                            raw_opt, shared_params,
                            retain_graph=True, create_graph=False,
                            allow_unused=True,
                        )
                        grads_beh = torch.autograd.grad(
                            raw_beh, shared_params,
                            retain_graph=True, create_graph=False,
                            allow_unused=True,
                        )

                        grad_opt_overall, grad_beh_overall = [], []
                        grad_opt_layers, grad_beh_layers = {}, {}

                        for (name, _), g_o, g_b in zip(shared_named_params, grads_opt, grads_beh):
                            if g_o is None or g_b is None:
                                continue
                            g_o_flat = g_o.detach().flatten()
                            g_b_flat = g_b.detach().flatten()
                            grad_opt_overall.append(g_o_flat)
                            grad_beh_overall.append(g_b_flat)
                            layer_name = name.split('.')[0]
                            if layer_name not in grad_opt_layers:
                                grad_opt_layers[layer_name] = []
                                grad_beh_layers[layer_name] = []
                            grad_opt_layers[layer_name].append(g_o_flat)
                            grad_beh_layers[layer_name].append(g_b_flat)

                        if grad_opt_overall and grad_beh_overall:
                            grad_opt_cat = torch.cat(grad_opt_overall)
                            grad_beh_cat = torch.cat(grad_beh_overall)
                            cos_sims["overall"] = F.cosine_similarity(grad_opt_cat, grad_beh_cat, dim=0).item()
                            for layer_name in grad_opt_layers:
                                g_o = torch.cat(grad_opt_layers[layer_name])
                                g_b = torch.cat(grad_beh_layers[layer_name])
                                cos_sims["layers"][layer_name] = F.cosine_similarity(g_o, g_b, dim=0).item()
                except Exception:

                    cos_sims = {"overall": 0.0, "layers": {}}


            if not torch.isfinite(total_loss):
                log.warning(
                    f"[step {self.global_step:>7}]  Non-finite loss detected "
                    f"(loss={total_loss.item():.4f}) — skipping batch, weights unchanged."
                )
                self.global_step += 1
                n_batches += 1
                continue

            total_loss.backward()

            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.max_grad_norm)


            if not torch.isfinite(grad_norm):
                log.warning(
                    f"[step {self.global_step:>7}]  Non-finite grad_norm "
                    f"(grad_norm={grad_norm.item()}) — skipping optimizer step, "
                    f"weights unchanged."
                )
                self.optimizer.zero_grad(set_to_none=True)
                self.global_step += 1
                n_batches += 1
                continue


            if grad_norm.item() > self.max_grad_norm * 10:
                log.warning(
                    f"[step {self.global_step:>7}]  Large grad_norm={grad_norm.item():.2f} "
                    f"(clipped to {self.max_grad_norm}) — possible instability."
                )

            def _compute_grad_norm(module_or_params):
                total_norm = 0.0
                params = module_or_params.parameters() if hasattr(module_or_params, 'parameters') else module_or_params
                for p in params:
                    if p.grad is not None:
                        param_norm = p.grad.detach().data.norm(2)
                        total_norm += param_norm.item() ** 2
                return total_norm ** 0.5

            grad_norms = {
                "grad_norm":             grad_norm.item(),
                "grad_norm_policy_head": _compute_grad_norm(self.model.policy_head)      if hasattr(self.model, 'policy_head')      else 0.0,
                "grad_norm_val":         _compute_grad_norm(self.model.value_head)        if hasattr(self.model, 'value_head')        else 0.0,
                "grad_norm_board_enc":   _compute_grad_norm(self.model.board_encoder)    if hasattr(self.model, 'board_encoder')    else 0.0,
                "grad_norm_move_enc":    _compute_grad_norm(self.model.move_encoder)     if hasattr(self.model, 'move_encoder')     else 0.0,
                "grad_norm_interactor":  _compute_grad_norm(self.model.interactor)       if hasattr(self.model, 'interactor')       else 0.0,
            }

            self.optimizer.step()

            b_sums, b_counts = self._compute_metrics(state, logits_opt, logits_beh, policy_opt_target, policy_beh_target, value_pred, value_target, elo, loss_meta, grad_norms, cos_sims, rep_metrics)

            for k, v in b_sums.items(): epoch_sums[k] += v
            for k, v in b_counts.items(): epoch_counts[k] += v
            n_batches += 1
            self.global_step += 1

            if n_batches == 1 or n_batches % log_every == 0:
                top1_key = 'policy/top1' if 'policy/top1' in b_sums else 'metrics/search_agreement'
                top1 = b_sums.get(top1_key, 0.0) / max(1.0, b_counts.get(top1_key, 1.0))

                loss_key = 'loss/policy' if 'loss/policy' in b_sums else 'loss/total'
                dual_loss = b_sums.get(loss_key, 0.0) / max(1.0, b_counts.get(loss_key, 1.0))

                lr = self.optimizer.param_groups[0]['lr']

                elapsed = max(1e-4, time.time() - epoch_start_time)
                batches_per_sec = n_batches / elapsed
                rem_batches = total_batches - n_batches
                eta_sec = int(rem_batches / batches_per_sec) if batches_per_sec > 0 and total_batches > 0 else 0
                hrs = eta_sec // 3600
                mins = (eta_sec % 3600) // 60
                secs = eta_sec % 60
                eta_str = f"{hrs:02d}h{mins:02d}m" if hrs > 0 else f"{mins:02d}m{secs:02d}s"
                pct = (n_batches / total_batches) * 100 if total_batches > 0 else 0

                log.info(
                    f"[step {self.global_step:>7} | {pct:.1f}% ETA: {eta_str}]  "
                    f"loss={b_sums.get('loss/total', 0.0)/max(1.0, b_counts.get('loss/total', 1.0)):.4f}  "
                    f"policy_loss={dual_loss:.4f}  "
                    f"value_loss={b_sums.get('loss/value_loss', 0.0)/max(1.0, b_counts.get('loss/value_loss', 1.0)):.4f}  "
                    f"top1_acc={top1:.3f}  "
                    f"lr={lr:.2e}"
                )

            if save_every_n_steps > 0 and self.global_step % save_every_n_steps == 0:
                ckpt_dir_path = Path("checkpoints/sl")
                ckpt_dir_path.mkdir(parents=True, exist_ok=True)
                step_ckpt_path = ckpt_dir_path / f"step_{self.global_step:07d}.pt"
                self.save_checkpoint(step_ckpt_path)
                log.info(f"💾 Intra-epoch checkpoint saved → {step_ckpt_path} (Step {self.global_step})")

        if n_batches == 0:
            log.warning("DataLoader returned 0 batches — check parquet_dir in sl_games.yaml.")
            return {}

        self._epoch_metrics = {k: epoch_sums[k] / max(1.0, epoch_counts[k]) for k in epoch_sums}
        self._epoch_metrics["train.lr"] = self.optimizer.param_groups[0]["lr"]
        return self._epoch_metrics

    def eval_epoch(self, loader) -> Dict[str, float]:
        from collections import defaultdict
        self.model.eval()
        epoch_sums = defaultdict(float)
        epoch_counts = defaultdict(float)
        n_batches = 0

        with torch.no_grad():
            import time
            epoch_start_time = time.time()
            total_batches = len(loader) if hasattr(loader, '__len__') else 0

            for state, legal_moves, padding_mask, policy_opt_target, policy_beh_target, elo, value_target in loader:
                state             = state.to(self.device)
                legal_moves       = legal_moves.to(self.device)
                padding_mask      = padding_mask.to(self.device)
                policy_opt_target = policy_opt_target.to(self.device)
                policy_beh_target = policy_beh_target.to(self.device)
                elo               = elo.to(self.device)
                value_target      = value_target.to(self.device)

                logits_opt, value_pred, rep_metrics = self.model(state, legal_moves, padding_mask, elo=elo, return_metrics=True)
                logits_beh = None

                ctx = Context(
                    state=None,
                    model=self.model,
                    step=self.global_step,
                    extra={
                        "refined_logits":    logits_opt,
                        "policy_opt_target": policy_opt_target,
                        "value_pred":        value_pred,
                        "value_target":      value_target,
                        "padding_mask":      padding_mask,
                    },
                )
                result: Result = self.loss_fn.execute(ctx)
                loss_meta = self.loss_fn.metrics()

                b_sums, b_counts = self._compute_metrics(state, logits_opt, logits_beh, policy_opt_target, policy_beh_target, value_pred, value_target, elo, loss_meta, None, None, rep_metrics)

                for k, v in b_sums.items(): epoch_sums[k] += v
                for k, v in b_counts.items(): epoch_counts[k] += v
                n_batches += 1

        if n_batches == 0:
            log.warning("Val DataLoader returned 0 batches.")
            return {}

        self.model.train()
        return {k: epoch_sums[k] / max(1.0, epoch_counts[k]) for k in epoch_sums}


    def step_scheduler(self) -> None:
        """Advance LR scheduler by one step.

        Call frequency must match how T_max was computed:
        - SL-only mode  : call once per epoch  → T_max = num_epochs
        - RL / SL-MCTS  : call once per optimizer step → T_max = total_steps
        """
        if self.scheduler is not None:
            self.scheduler.step()

    def save_checkpoint(self, path: str | Path, metadata: dict | None = None) -> Path:
        """Save full training state — model, optimizer, scheduler, step, and optional metadata."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "global_step": self.global_step,
                "model":       self.model.state_dict(),
                "optimizer":   self.optimizer.state_dict(),
                "scheduler":   self.scheduler.state_dict() if self.scheduler else None,
                "metadata":    metadata,
                "rng_state":   {
                    "torch":  torch.random.get_rng_state(),
                    "cuda":   torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                    "python": random.getstate(),
                    "numpy":  np.random.get_state(),
                },
            },
            path,
        )
        log.info(f"Checkpoint saved   → {path}  (step {self.global_step})")
        return path

    def load_checkpoint(self, path: str | Path, start_epoch: int = 1, override_lr: bool = True, restore_step: bool = True, restore_opt: bool = True, restore_scheduler: bool = True) -> dict | None:
        """Restore full training state from a checkpoint file. Returns metadata dict if present."""


        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        state_dict = ckpt["model"]
        current_state = self.model.state_dict()
        for k in list(state_dict.keys()):
            if k in current_state:
                src_shape = state_dict[k].shape
                dst_shape = current_state[k].shape
                if src_shape != dst_shape:
                    if (state_dict[k].dim() == 4
                            and src_shape[0] == dst_shape[0]
                            and src_shape[2:] == dst_shape[2:]
                            and src_shape[1] < dst_shape[1]):
                        extra = dst_shape[1] - src_shape[1]
                        pad = torch.zeros(dst_shape[0], extra, *dst_shape[2:],
                                          dtype=state_dict[k].dtype)
                        state_dict[k] = torch.cat([state_dict[k], pad], dim=1)
                        log.info(
                            f"Expanded checkpoint weight '{k}': {list(src_shape)} → {list(dst_shape)} "
                            f"(zero-padded {extra} new in-channels)."
                        )
                    else:
                        log.warning(f"Discarding mismatched shape for key: {k} in checkpoint.")
                        state_dict.pop(k)
        self.model.load_state_dict(state_dict, strict=False)

        if restore_opt:
            opt_state = ckpt.get("optimizer")
            if opt_state is None:
                log.warning("Optimizer state is None in checkpoint. Starting with fresh optimizer.")
            else:
                try:
                    self.optimizer.load_state_dict(opt_state)
                except (ValueError, KeyError, AttributeError) as e:
                    log.warning(f"Could not load optimizer state: {e}. Starting with fresh optimizer.")

        if restore_scheduler and self.scheduler is not None and ckpt.get("scheduler"):
            try:
                self.scheduler.load_state_dict(ckpt["scheduler"])
            except ValueError as e:
                log.warning(f"Could not load scheduler state: {e}. Starting with fresh scheduler.")
        if restore_step:
            self.global_step = ckpt.get("global_step", 0)

        rng_state = ckpt.get("rng_state")
        if rng_state:
            try:
                torch.random.set_rng_state(rng_state["torch"])
                if torch.cuda.is_available() and rng_state.get("cuda"):
                    torch.cuda.set_rng_state_all(rng_state["cuda"])
                random.setstate(rng_state["python"])
                np.random.set_state(rng_state["numpy"])
                log.info("RNG state restored from checkpoint.")
            except Exception as e:
                log.warning(f"Could not restore RNG state: {e}. Continuing with current RNG.")
        log.info(f"Checkpoint loaded  ← {path}  (step {self.global_step})")

        if override_lr:
            mode = self.cfg.get("mode", "sl")
            if mode == "sl_mcts":
                target_lr = self.cfg.sl_mcts.get("lr", self.cfg.training.optimizer.get("lr", None)) if hasattr(self.cfg, "sl_mcts") else self.cfg.training.optimizer.get("lr", None)
                epochs = self.cfg.sl_mcts.get("epochs", 10) if hasattr(self.cfg, "sl_mcts") else 10
                total_pos = self.cfg.sl_mcts.get("num_positions", 2000) if hasattr(self.cfg, "sl_mcts") else 2000
                bs = self.cfg.sl_mcts.get("batch_size", 128) if hasattr(self.cfg, "sl_mcts") else 128
                target_T_max = max(1, int((total_pos * epochs) / float(bs)))
            elif mode in ("rl", "rl_train", "auto"):
                target_lr = self.cfg.rl.get("lr", self.cfg.training.optimizer.get("lr", None)) if hasattr(self.cfg, "rl") else self.cfg.training.optimizer.get("lr", None)
                epochs = self.cfg.rl.get("num_iterations", 15) if hasattr(self.cfg, "rl") else 15
                target_T_max = 5000
            else:
                target_lr = self.cfg.sl.get("lr", self.cfg.training.optimizer.get("lr", None)) if hasattr(self.cfg, "sl") else self.cfg.training.optimizer.get("lr", None)
                epochs = self.cfg.sl.get("epochs", 10) if hasattr(self.cfg, "sl") else 10
                target_T_max = max(1, epochs - start_epoch + 1)

            if target_lr is not None:
                for param_group in self.optimizer.param_groups:
                    param_group["lr"] = float(target_lr)
                log.info(f"Forced optimizer learning rate → {float(target_lr):.2e}")

            sched_cfg = self.cfg.training.lr_schedule
            is_cosine = (sched_cfg.get("name", "cosine") == "cosine") if sched_cfg is not None else False
            if is_cosine:
                eta_min = float(sched_cfg.get("eta_min", 1e-5))
                t_max = sched_cfg.get("T_max", target_T_max)

                self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    self.optimizer,
                    T_max=t_max,
                    eta_min=eta_min,
                )
                log.info(
                    f"Reset CosineAnnealingLR scheduler: start_lr={float(target_lr):.2e}, "
                    f"eta_min={eta_min:.2e}, T_max={t_max}"
                )


        return ckpt.get("metadata")

    def export_torchscript(self, path: str | Path) -> Path:
        """
        Trace model to TorchScript (CPU), save, then restore model to training device.
        The exported file is what run.py loads as the initial champion for Phase 2.
        """
        ts_path = export_torchscript(self.model, path)
        self.model.to(self.device)   
        return ts_path

    def metrics(self) -> Dict[str, float]:
        """Last epoch's averaged metrics dict."""
        return self._epoch_metrics
