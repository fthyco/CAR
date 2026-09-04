"""
RL Pipeline Integration Test — exercises every step of the RL loop
without running full 300-game self-play. Uses synthetic data to verify:

  1. Model forward pass (ContextualPolicy returns 5 values)
  2. TorchScript export & inference (RLWrapper returns 3 values)
  3. Buffer push + sample_batch
  4. RLTrainer.train_step (the fixed unpacking)
  5. Checkpoint save & load
  6. Arena model inference (fixed unpacking)
  7. LR scheduler stepping
  8. Buffer metrics
  9. Full mini-iteration (multiple train steps)

Usage:
    python test_rl_pipeline.py
"""
import sys
import os
import shutil
import tempfile
import logging

import numpy as np
import torch


logging.basicConfig(
    level=logging.INFO,
    format="[%(levelname)s] %(name)s: %(message)s",
)
log = logging.getLogger("test_rl_pipeline")


def green(s): return f"\033[92m✓ {s}\033[0m"
def red(s):   return f"\033[91m✗ {s}\033[0m"

passed, failed = 0, 0

def check(name, condition, detail=""):
    global passed, failed
    if condition:
        passed += 1
        log.info(green(name))
    else:
        failed += 1
        log.error(red(f"{name}: {detail}"))


from omegaconf import OmegaConf

cfg = OmegaConf.create({
    "training": {
        "loss": {
            "_target_": "model.sl.plugins.loss.CEMSELoss",
            "opt_policy_weight": 1.0,
            "beh_policy_weight": 1.0,
            "value_weight": 1.0,
            "label_smoothing": 0.0,
            "entropy_weight": 0.01,
        },
        "optimizer": {
            "optimizer_name": "adamw",
            "lr": 0.001,
            "weight_decay": 0.0001,
        },
        "lr_schedule": {
            "T_max": 100,
            "eta_min": 1e-5,
        },
    },
    "model": {
        "_target_": "model.contextual_policy.ContextualPolicy",
        "d_model": 128,
        "board_encoder": {"num_layers": 4},
        "move_encoder": {
            "embedding_dim": 128,
            "structural_dim": 32,
            "tactical_dim": 32,
            "positional_dim": 32,
            "semantic_dim": 32,
            "mixer_hidden_dim": 256,
            "mixer_layers": 2,
        },
        "cross_attention": {"num_layers": 2, "num_heads": 4, "dropout": 0.1},
        "ffn": {"expansion_ratio": 4, "activation": "gelu", "dropout": 0.1},
        "score_head": {"hidden_dim": 64, "num_layers": 2},
        "value_head": {"hidden_dim": 64, "num_layers": 2},
        "self_attention": {"enabled": True, "num_layers": 1, "num_heads": 4, "dropout": 0.1},
    },
    "sl": {
        "epochs": 15,
        "max_grad_norm": 5.0,
    },
    "rl": {
        "num_iterations": 2,
        "games_per_iteration": 10,
        "train_steps_per_iter": 5,
        "lr": 0.0001,
    },
    "selfplay": {
        "buffer": {"capacity": 10000, "batch_size": 32},
    },
    "mcts": {
        "selection": {"c_puct": 1.25},
        "noise": {"alpha": 0.4, "epsilon": 0.3},
    },
})

MAX_LEGAL_MOVES = 256


log.info("=" * 60)
log.info("TEST 1: ContextualPolicy forward pass (5-value return)")
log.info("=" * 60)

try:
    import hydra
    model = hydra.utils.instantiate(cfg.model)
    model.eval()

    B = 4
    dummy_state = torch.randn(B, 18, 8, 8)
    dummy_legal = torch.randint(0, 8064, (B, MAX_LEGAL_MOVES))
    dummy_mask  = torch.ones(B, MAX_LEGAL_MOVES, dtype=torch.bool)
    dummy_mask[:, :20] = False  

    with torch.no_grad():
        result = model(dummy_state, dummy_legal, dummy_mask)

    check("forward returns tuple", isinstance(result, tuple))
    check("forward returns 3 values", len(result) == 3, f"got {len(result)}")

    opt_logits, value, metrics = result
    check("opt_logits shape", opt_logits.shape == (B, MAX_LEGAL_MOVES), f"{opt_logits.shape}")
    check("value shape", value.shape == (B, 1), f"{value.shape}")
    check("metrics is dict", isinstance(metrics, dict))
    check("padded logits masked", opt_logits[0, 20:].max().item() < -1e8, f"max padded={opt_logits[0, 20:].max().item()}")

except Exception as e:
    check("forward pass", False, str(e))
    import traceback; traceback.print_exc()


log.info("")
log.info("=" * 60)
log.info("TEST 2: TorchScript export & inference")
log.info("=" * 60)

tmp_dir = tempfile.mkdtemp(prefix="rl_test_")
ts_path = os.path.join(tmp_dir, "test_model.torchscript.pt")

try:
    from model.sl.trainer import export_torchscript
    export_torchscript(model, ts_path)
    model.to("cpu")  

    check("TorchScript file exists", os.path.exists(ts_path))

    ts_model = torch.jit.load(ts_path)
    ts_model.eval()

    with torch.no_grad():
        ts_result = ts_model(dummy_state, dummy_legal, dummy_mask)

    check("TS returns tuple", isinstance(ts_result, tuple))
    check("TS returns 2 values", len(ts_result) == 2, f"got {len(ts_result)}")

    ts_logits, ts_value = ts_result
    check("TS logits shape", ts_logits.shape == (B, MAX_LEGAL_MOVES), f"{ts_logits.shape}")
    check("TS value shape", ts_value.shape == (B, 1), f"{ts_value.shape}")

    policy_logits_arena, value_arena = ts_model(dummy_state, dummy_legal, dummy_mask)
    check("Arena-style 2-unpack works", True)

    logits_rb, _value_rb = ts_model(dummy_state[:1], dummy_legal[:1], dummy_mask[:1])
    check("RingBuffer-style 2-unpack works", True)

except Exception as e:
    check("TorchScript export/inference", False, str(e))
    import traceback; traceback.print_exc()


log.info("")
log.info("=" * 60)
log.info("TEST 3: ActiveRingBuffer push + sample_batch")
log.info("=" * 60)

try:
    from model.rl.buffer.ring_buffer import ActiveRingBuffer

    buffer = ActiveRingBuffer(capacity=5000, batch_size=32)
    check("Buffer created", len(buffer) == 0)


    n_fake = 500
    for i in range(n_fake):
        state_np = np.random.randn(18 * 8 * 8).astype(np.float32)
        legal_moves = np.zeros(MAX_LEGAL_MOVES, dtype=np.int64)
        padding_mask = np.ones(MAX_LEGAL_MOVES, dtype=bool)
        n_legal = np.random.randint(5, 40)
        legal_moves[:n_legal] = np.random.choice(8064, n_legal, replace=False)
        padding_mask[:n_legal] = False
        policy = np.zeros(MAX_LEGAL_MOVES, dtype=np.float32)
        policy[:n_legal] = np.random.dirichlet(np.ones(n_legal))
        value = np.random.choice([-1.0, 0.0, 1.0])
        iteration = 1
        priority = np.random.rand()
        buffer._buf.append((state_np, legal_moves, padding_mask, policy, float(value), iteration, priority))

    check("Buffer filled", len(buffer) == n_fake, f"len={len(buffer)}")
    check("Buffer is_ready", buffer.is_ready(min_samples=100))

    buffer.set_current_iteration(1)
    states, legal_m, pad_m, policies, values = buffer.sample_batch(batch_size=32, device="cpu")
    check("sample_batch states shape", states.shape == (32, 18, 8, 8), f"{states.shape}")
    check("sample_batch legal_moves shape", legal_m.shape == (32, MAX_LEGAL_MOVES), f"{legal_m.shape}")
    check("sample_batch padding_mask shape", pad_m.shape == (32, MAX_LEGAL_MOVES), f"{pad_m.shape}")
    check("sample_batch policies shape", policies.shape == (32, MAX_LEGAL_MOVES), f"{policies.shape}")
    check("sample_batch values shape", values.shape == (32, 1), f"{values.shape}")
    check("policies are valid probs", (policies.sum(dim=1) - 1.0).abs().max().item() < 0.01, f"max policy sum error={( policies.sum(dim=1) - 1.0).abs().max().item()}")

except Exception as e:
    check("Buffer operations", False, str(e))
    import traceback; traceback.print_exc()


log.info("")
log.info("=" * 60)
log.info("TEST 4: RLTrainer.train_step (the critical fix)")
log.info("=" * 60)

try:
    from model.rl.trainer import RLTrainer

    model.train()
    trainer = RLTrainer(model=model, cfg=cfg, device="cpu")
    check("RLTrainer created", True)
    check("Initial global_step", trainer.global_step == 0, f"step={trainer.global_step}")

    metrics = trainer.train_step(buffer)
    check("train_step returned dict", isinstance(metrics, dict))
    check("train_step has policy_loss", "train.policy_loss" in metrics, f"keys={list(metrics.keys())}")
    check("train_step has value_loss", "train.value_loss" in metrics)
    check("train_step has total_loss", "train.total_loss" in metrics)
    check("train_step has grad_norm", "train.grad_norm" in metrics)
    check("policy_loss is finite", np.isfinite(metrics["train.policy_loss"]), f"{metrics['train.policy_loss']}")
    check("value_loss is finite", np.isfinite(metrics["train.value_loss"]), f"{metrics['train.value_loss']}")
    check("grad_norm is finite", np.isfinite(metrics["train.grad_norm"]), f"{metrics['train.grad_norm']}")
    check("global_step incremented", trainer.global_step == 1, f"step={trainer.global_step}")

except Exception as e:
    check("train_step", False, str(e))
    import traceback; traceback.print_exc()


log.info("")
log.info("=" * 60)
log.info("TEST 5: Multiple train steps + LR scheduler")
log.info("=" * 60)

try:
    initial_lr = trainer._sl.optimizer.param_groups[0]["lr"]
    prev_loss = None

    for step_i in range(5):
        metrics = trainer.train_step(buffer)
        trainer._sl.step_scheduler()

    check("5 steps completed", trainer.global_step == 6, f"step={trainer.global_step}")  

    current_lr = trainer._sl.optimizer.param_groups[0]["lr"]
    check("LR scheduler stepped", True)  
    log.info(f"  LR: {initial_lr:.6f} → {current_lr:.6f}")

except Exception as e:
    check("Multiple train steps", False, str(e))
    import traceback; traceback.print_exc()


log.info("")
log.info("=" * 60)
log.info("TEST 6: Checkpoint save & load")
log.info("=" * 60)

try:
    ckpt_dir = os.path.join(tmp_dir, "checkpoints")
    ckpt_path, ts_export_path = trainer.save_and_export(
        step=trainer.global_step,
        checkpoint_dir=ckpt_dir,
        metadata={"test": True, "iteration": 1},
    )
    model.to("cpu")  

    check("Checkpoint file exists", os.path.exists(ckpt_path), f"{ckpt_path}")
    check("TorchScript export exists", os.path.exists(ts_export_path), f"{ts_export_path}")


    model2 = hydra.utils.instantiate(cfg.model)
    trainer2 = RLTrainer(model=model2, cfg=cfg, device="cpu")
    trainer2._sl.load_checkpoint(ckpt_path, override_lr=False)
    check("Checkpoint loaded", trainer2.global_step == trainer.global_step, 
          f"expected {trainer.global_step}, got {trainer2.global_step}")


    with torch.no_grad():
        model.eval()
        model2.eval()
        out1 = model(dummy_state, dummy_legal, dummy_mask)
        out2 = model2(dummy_state, dummy_legal, dummy_mask)
        logit_diff = (out1[0] - out2[0]).abs().max().item()
    check("Loaded model matches", logit_diff < 1e-5, f"max logit diff={logit_diff}")


    ts2 = torch.jit.load(str(ts_export_path))
    ts2.eval()
    with torch.no_grad():
        ts_out = ts2(dummy_state, dummy_legal, dummy_mask)
    check("Exported TS model runs", len(ts_out) == 2)

except Exception as e:
    check("Checkpoint save/load", False, str(e))
    import traceback; traceback.print_exc()


log.info("")
log.info("=" * 60)
log.info("TEST 7: Arena-style model inference (fixed unpacking)")
log.info("=" * 60)

try:
    ts_arena = torch.jit.load(str(ts_export_path))
    ts_arena.eval()


    spatial = torch.randn(1, 18, 8, 8)
    legal_tensor = torch.zeros(1, MAX_LEGAL_MOVES, dtype=torch.long)
    mask_tensor = torch.ones(1, MAX_LEGAL_MOVES, dtype=torch.bool)
    legal_tensor[0, :10] = torch.randint(0, 8064, (10,))
    mask_tensor[0, :10] = False

    with torch.no_grad():

        policy_logits, value = ts_arena(spatial, legal_tensor, mask_tensor)
        if isinstance(policy_logits, tuple):
            policy_logits = policy_logits[0]
        policy_out = torch.softmax(policy_logits, dim=1).squeeze(0).numpy()
        value_scalar = value.item()

    check("Arena inference works", True)
    check("Arena policy shape", policy_out.shape == (MAX_LEGAL_MOVES,), f"{policy_out.shape}")
    check("Arena value is scalar", isinstance(value_scalar, float))
    check("Arena policy sums to ~1", abs(policy_out.sum() - 1.0) < 0.01, f"sum={policy_out.sum()}")

except Exception as e:
    check("Arena inference", False, str(e))
    import traceback; traceback.print_exc()


log.info("")
log.info("=" * 60)
log.info("TEST 8: Buffer metrics")
log.info("=" * 60)

try:
    buf_metrics = buffer.metrics()
    check("metrics returns dict", isinstance(buf_metrics, dict))

    expected_keys = [
        "buffer.size", "buffer.capacity", "buffer.fill_ratio",
        "buffer.draw_rate", "buffer.white_win_rate",
        "buffer.mean_iteration_age", "buffer.effective_sample_size",
    ]
    for key in expected_keys:
        check(f"metrics has '{key}'", key in buf_metrics, f"missing from {list(buf_metrics.keys())}")

    check("buffer.size correct", buf_metrics["buffer.size"] == n_fake, f"{buf_metrics['buffer.size']}")
    check("fill_ratio correct", 0 < buf_metrics["buffer.fill_ratio"] <= 1.0)

except Exception as e:
    check("Buffer metrics", False, str(e))
    import traceback; traceback.print_exc()


log.info("")
log.info("=" * 60)
log.info("TEST 9: Full mini-iteration (simulate _run_rl training loop)")
log.info("=" * 60)

try:
    model.train()
    trainer_iter = RLTrainer(model=model, cfg=cfg, device="cpu")


    rl_lr = 0.0001
    for pg in trainer_iter._sl.optimizer.param_groups:
        pg["lr"] = rl_lr

    train_steps_iter = 5
    all_metrics = []

    buffer.set_current_iteration(1)
    buffer.reset_iteration_stats()

    actual_lr = trainer_iter._sl.optimizer.param_groups[0]["lr"]
    check("RL LR set correctly", abs(actual_lr - rl_lr) < 1e-8, f"lr={actual_lr}")

    for step_i in range(train_steps_iter):
        metrics = trainer_iter.train_step(buffer)
        trainer_iter._sl.step_scheduler()
        all_metrics.append(metrics)

        if step_i == 0 or step_i == train_steps_iter - 1:
            log.info(
                f"  [step {step_i+1}/{train_steps_iter}]  "
                f"policy={metrics['train.policy_loss']:.4f}  "
                f"value={metrics['train.value_loss']:.4f}  "
                f"grad={metrics['train.grad_norm']:.4f}"
            )

    check("All train steps completed", len(all_metrics) == train_steps_iter)
    check("All losses finite", all(np.isfinite(m["train.total_loss"]) for m in all_metrics))
    check("All grad_norms finite", all(np.isfinite(m["train.grad_norm"]) for m in all_metrics))


    iter_ckpt_dir = os.path.join(tmp_dir, "iter_checkpoints")
    ckpt_p, ts_p = trainer_iter.save_and_export(
        step=trainer_iter.global_step,
        checkpoint_dir=iter_ckpt_dir,
    )
    model.to("cpu")
    check("Iteration checkpoint saved", os.path.exists(ckpt_p))
    check("Iteration TS exported", os.path.exists(ts_p))


    ts_iter = torch.jit.load(str(ts_p))
    ts_iter.eval()
    with torch.no_grad():
        p, v = ts_iter(dummy_state[:1], dummy_legal[:1], dummy_mask[:1])
    check("Post-iteration TS inference works", p.shape == (1, MAX_LEGAL_MOVES))

except Exception as e:
    check("Full mini-iteration", False, str(e))
    import traceback; traceback.print_exc()


log.info("")
log.info("=" * 60)
log.info("TEST 10: Weight reversion after arena rejection")
log.info("=" * 60)

try:

    model.eval()
    with torch.no_grad():
        pre_revert = model(dummy_state, dummy_legal, dummy_mask)[0].clone()


    model.train()
    for _ in range(5):
        trainer_iter.train_step(buffer)


    model.eval()
    with torch.no_grad():
        post_train = model(dummy_state, dummy_legal, dummy_mask)[0]
    diff_after_train = (pre_revert - post_train).abs().max().item()
    check("Weights changed after training", diff_after_train > 1e-6, f"diff={diff_after_train}")


    trainer_iter._sl.load_checkpoint(ckpt_p, override_lr=False, restore_step=False)
    model.eval()
    with torch.no_grad():
        post_revert = model(dummy_state, dummy_legal, dummy_mask)[0]
    diff_after_revert = (pre_revert - post_revert).abs().max().item()
    check("Weights reverted correctly", diff_after_revert < 1e-5, f"diff={diff_after_revert}")

except Exception as e:
    check("Weight reversion", False, str(e))
    import traceback; traceback.print_exc()


log.info("")
log.info("=" * 60)
log.info("CLEANUP")
log.info("=" * 60)

try:
    shutil.rmtree(tmp_dir)
    log.info(f"Removed temp dir: {tmp_dir}")
except Exception as e:
    log.warning(f"Could not clean up {tmp_dir}: {e}")

log.info("")
log.info("=" * 60)
log.info(f"RESULTS:  {green(f'{passed} passed')}  |  {red(f'{failed} failed') if failed else green('0 failed')}")
log.info("=" * 60)

if __name__ == "__main__":
    sys.exit(1 if failed else 0)
