import os
import sys
import random
import time
from pathlib import Path
from typing import Iterator, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import hydra
from omegaconf import DictConfig
from torch.utils.data import IterableDataset, DataLoader
import mlflow

sys.path.insert(0, "/home/malik/repos/Alpha_zero")

from model.sl.plugins.loss import DualLogitSLLoss
from model.base_state import Context
import argparse as _ap
_orig_expand_help = _ap.HelpFormatter._expand_help

def _safe_expand_help(self, action):
    if not isinstance(getattr(action, "help", None), str):
        action.help = ""
    return _orig_expand_help(self, action)
_ap.HelpFormatter._expand_help = _safe_expand_help

import logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("TrainExternal")

class LC0Dataset(IterableDataset):
    def __init__(self, encoded_dir: str, chunk_size: int = 512, batch_size: int = 128, shuffle_buffer_size: int = 32768):
        self.files = list(Path(encoded_dir).glob("*.parquet"))
        self.chunk_size = chunk_size
        self.batch_size = batch_size
        self.shuffle_buffer_size = max(shuffle_buffer_size, batch_size)

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        try:
            import pyarrow as pa
            files = list(self.files)
            worker_info = torch.utils.data.get_worker_info()
            if worker_info is not None:
                files = files[worker_info.id :: worker_info.num_workers]
            random.shuffle(files)

            s_buf, p_buf, v_buf = [], [], []
            cur_rows = 0

            for file_path in files:
                with pq.ParquetFile(file_path) as pf:
                    for batch in pf.iter_batches(batch_size=self.chunk_size, columns=["state", "policy", "value"]):
                        states_raw = batch["state"].to_pylist()
                        policies_raw = batch["policy"].to_pylist()
                        values_raw = batch["value"].to_pylist()

                        n = len(states_raw)
                        if n == 0:
                            continue

                        s_np = np.frombuffer(b"".join(states_raw), dtype=np.float32).reshape(n, 18, 8, 8).copy()
                        p_np = np.frombuffer(b"".join(policies_raw), dtype=np.float32).reshape(n, -1).copy()

                        s_t = torch.from_numpy(s_np)
                        p_t = torch.from_numpy(p_np)
                        v_t = torch.tensor(values_raw, dtype=torch.float32)

                        s_buf.append(s_t)
                        p_buf.append(p_t)
                        v_buf.append(v_t)
                        cur_rows += n

                        if cur_rows >= self.shuffle_buffer_size:
                            cat_s = torch.cat(s_buf, dim=0)
                            cat_p = torch.cat(p_buf, dim=0)
                            cat_v = torch.cat(v_buf, dim=0)

                            indices = torch.randperm(cur_rows)
                            cat_s = cat_s[indices]
                            cat_p = cat_p[indices]
                            cat_v = cat_v[indices]

                            for i in range(0, cur_rows - self.batch_size + 1, self.batch_size):
                                yield (
                                    cat_s[i:i+self.batch_size],
                                    cat_p[i:i+self.batch_size],
                                    cat_v[i:i+self.batch_size]
                                )

                            rem = cur_rows % self.batch_size
                            if rem > 0:
                                s_buf = [cat_s[-rem:]]
                                p_buf = [cat_p[-rem:]]
                                v_buf = [cat_v[-rem:]]
                                cur_rows = rem
                            else:
                                s_buf, p_buf, v_buf = [], [], []
                                cur_rows = 0

                        del states_raw, policies_raw, values_raw, batch, s_np, p_np
                pa.default_memory_pool().release_unused()

            if cur_rows > 0:
                cat_s = torch.cat(s_buf, dim=0)
                cat_p = torch.cat(p_buf, dim=0)
                cat_v = torch.cat(v_buf, dim=0)

                indices = torch.randperm(cur_rows)
                cat_s = cat_s[indices]
                cat_p = cat_p[indices]
                cat_v = cat_v[indices]

                for i in range(0, cur_rows, self.batch_size):
                    end_idx = min(i + self.batch_size, cur_rows)
                    yield (cat_s[i:end_idx], cat_p[i:end_idx], cat_v[i:end_idx])

        except Exception as e:
            import traceback
            traceback.print_exc()
            raise e

@hydra.main(config_path="../../conf", config_name="config", version_base="1.2")
def main(cfg: DictConfig):
    sl_mcts_cfg = cfg.get("sl_mcts", {})

    PARQUET_DIR = "/home/malik/repos/Alpha_zero/external_train/data/converted"

    BASE_CHECKPOINT = sl_mcts_cfg.get("resume_from")
    if not BASE_CHECKPOINT:
        BASE_CHECKPOINT = "checkpoints/sl/epoch_005_converted.pt"

    OUTPUT_DIR = sl_mcts_cfg.get("checkpoint_dir", "external_train/run/checkpoints")
    BATCH_SIZE = sl_mcts_cfg.get("batch_size", 128)
    EPOCHS = sl_mcts_cfg.get("epochs", 5)
    LOG_EVERY = sl_mcts_cfg.get("log_every_n_steps", 5)
    LR = float(sl_mcts_cfg.get("lr", 8e-4))
    WD = float(cfg.training.optimizer.get("weight_decay", 1e-4))
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    log.info("="*80)
    log.info("   TRAINING ON EXTERNAL LC0 DATASET (STREAMING NATIVE)")
    log.info("="*80)

    mlflow.set_experiment(cfg.experiment.name)
    run_id = cfg.experiment.get("run_id", None)
    active_run = mlflow.start_run(run_id=run_id) if run_id else mlflow.start_run()

    with active_run:
        model = hydra.utils.instantiate(cfg.model)
        model.to(DEVICE)

        if os.path.exists(BASE_CHECKPOINT):
            log.info(f"Loading base weights from {BASE_CHECKPOINT}...")
            ckpt = torch.load(BASE_CHECKPOINT, map_location=DEVICE, weights_only=False)
            sd = ckpt.get("model", ckpt)
            clean_sd = {}
            model_sd = model.state_dict()
            for k, v in sd.items():
                if k in model_sd and model_sd[k].shape != v.shape:
                    log.warning(f"Dropping {k} (shape mismatch)")
                else:
                    clean_sd[k] = v
            model.load_state_dict(clean_sd, strict=False)
            log.info("Loaded base weights successfully. Entire network will co-optimize jointly!")
        else:
            log.warning("Base checkpoint not found. Training everything from scratch!")

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=WD)
        loss_fn = hydra.utils.instantiate(cfg.training.loss)

        log.info(f"Initializing lightning-fast SL PyArrow DataLoader from {PARQUET_DIR}...")
        dataset = LC0Dataset(PARQUET_DIR, chunk_size=BATCH_SIZE * 4, batch_size=BATCH_SIZE, shuffle_buffer_size=8192)
        train_loader = DataLoader(dataset, batch_size=None, num_workers=2, pin_memory=True)

        model.train()
        global_step = 0
        os.makedirs(OUTPUT_DIR, exist_ok=True)

        import pyarrow.parquet as pq
        total_rows = sum(pq.ParquetFile(f).metadata.num_rows for f in Path(PARQUET_DIR).glob("*.parquet"))
        steps_per_epoch = max(1, total_rows // BATCH_SIZE)
        log.info(f"Total rows in dataset: {total_rows} (~{steps_per_epoch} steps per epoch)")

        for epoch in range(1, EPOCHS + 1):
            log.info(f"--- Epoch {epoch}/{EPOCHS} ---")
            epoch_loss = 0.0
            epoch_saves = 0
            epoch_hurts = 0
            epoch_empty_rows = 0
            epoch_start_time = time.time()

            for step, (state, policy, value) in enumerate(train_loader, 1):
                state = state.to(DEVICE, non_blocking=True)
                policy = policy.to(DEVICE, non_blocking=True)
                value = value.to(DEVICE, non_blocking=True).unsqueeze(-1)

                optimizer.zero_grad(set_to_none=True)

                B = state.size(0)

                mask = policy > 1e-6
                lengths = mask.sum(dim=1)
                max_len = int(lengths.max().clamp(min=1).item())

                col_indices = mask.cumsum(dim=1) - 1
                legal_moves = torch.zeros((B, max_len), dtype=torch.long, device=DEVICE)
                padding_mask = torch.ones((B, max_len), dtype=torch.bool, device=DEVICE)

                nz = mask.nonzero(as_tuple=True)
                row_idx, orig_idx = nz[0], nz[1]
                col_idx = col_indices[row_idx, orig_idx]

                legal_moves[row_idx, col_idx] = orig_idx
                padding_mask[row_idx, col_idx] = False

                empty_rows = (lengths == 0)
                num_empty = empty_rows.sum().item()
                if num_empty > 0:
                    legal_moves[empty_rows, 0] = 0
                    padding_mask[empty_rows, 0] = False

                p_target = torch.gather(policy, 1, legal_moves)
                p_target = p_target.masked_fill(padding_mask, 0.0)
                p_target = p_target / (p_target.sum(dim=1, keepdim=True).clamp_min(1e-8))

                policy_logits, value_pred, rep_metrics = model(
                    state, legal_moves, padding_mask, return_metrics=True
                )

                ctx = Context(
                    state=state,
                    model=model,
                    step=global_step,
                    extra={
                        "policy_opt_logits": policy_logits,
                        "policy_opt_target": p_target,
                        "value_pred": value_pred,
                        "value_target": value,
                        "padding_mask": padding_mask,
                        "base_logits": rep_metrics.get("base_logits"),
                        "surprise_logits": rep_metrics.get("surprise_logits"),
                    }
                )

                result = loss_fn.execute(ctx)
                loss = result.value

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()

                epoch_loss += loss.item()
                global_step += 1

                with torch.no_grad():
                    opt_target_idx = p_target.argmax(dim=1)
                    base_preds = rep_metrics.get("base_logits").argmax(dim=1)
                    dual_preds = policy_logits.argmax(dim=1)

                    base_correct = (base_preds == opt_target_idx)
                    dual_correct = (dual_preds == opt_target_idx)

                    saves = (dual_correct & ~base_correct).sum().item()
                    hurts = (~dual_correct & base_correct).sum().item()

                    epoch_saves += saves
                    epoch_hurts += hurts
                    epoch_empty_rows += num_empty

                if step % LOG_EVERY == 0:
                    metrics = loss_fn.metrics()
                    metrics["train/batch_saves"] = saves
                    metrics["train/batch_hurts"] = hurts
                    metrics["train/batch_net_saves"] = saves - hurts
                    metrics["train/batch_empty_rows"] = num_empty
                    metrics["train/epoch_net_saves"] = epoch_saves - epoch_hurts
                    metrics["train/epoch_empty_rows"] = epoch_empty_rows
                    metrics["train/loss"] = loss.item()

                    mlflow.log_metrics(metrics, step=global_step)

                    elapsed = max(time.time() - epoch_start_time, 1e-3)
                    speed = step / elapsed
                    remaining_steps = max(0, steps_per_epoch - step)
                    eta_seconds = remaining_steps / speed if speed > 0 else 0
                    eta_str = time.strftime('%H:%M:%S', time.gmtime(eta_seconds))

                    log.info(
                        f"[E{epoch} | Step {step:4d}/{steps_per_epoch}]  "
                        f"ETA: {eta_str}  "
                        f"total={loss.item():.4f}  "
                        f"base_pol={metrics.get('loss/base_policy_loss', 0.0):.4f}  "
                        f"dual_pol={metrics.get('loss/dual_policy_loss', 0.0):.4f}  "
                        f"value={metrics.get('loss/value_loss', 0.0):.4f}  "
                        f"val_err={metrics.get('metrics/value_mae', 0.0):.4f}  "
                        f"agree={metrics.get('metrics/search_agreement', 0.0):.1%}  "
                        f"net_saves={saves-hurts:+3d}  "
                        f"empty_rows={num_empty}  "
                        f"speed={speed:.1f} step/s"
                    )

            out_path = os.path.join(OUTPUT_DIR, f"lc0_train_epoch_{epoch:03d}.pt")
            torch.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch,
                "global_step": global_step
            }, out_path)
            log.info(f"✅ Epoch {epoch} complete! Saved checkpoint to {out_path}")

if __name__ == "__main__":
    main()
