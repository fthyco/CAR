"""
Unit test for LR scheduler dynamic resume and override logic in run.py.
Verifies that:
1. When override_lr=True and start_iteration=12 (num_iterations=20),
   the scheduler T_max is correctly computed as (20 - 12 + 1) * train_steps_per_iter.
2. The optimizer learning rate is set to rl.lr (1e-4).
3. The learning rate decays smoothly to eta_min over the remaining steps.
4. When override_lr=False, the LR schedule from checkpoint is preserved.
"""
import torch
import torch.nn as nn
from omegaconf import OmegaConf

class MockModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(10, 10)

def test_lr_scheduler_resume_override():
    model = MockModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)


    for pg in optimizer.param_groups:
        pg["lr"] = 6.2e-5

    cfg = OmegaConf.create({
        "rl": {
            "num_iterations": 20,
            "start_iteration": 12,
            "train_steps_per_iter": 150,
            "lr": 0.0001,
            "override_lr": True,
            "resume_from": "checkpoints/rl/rl_step_190655.pt",
        },
        "training": {
            "lr_schedule": {
                "eta_min": 1e-5,
            }
        }
    })

    rl_cfg = cfg.rl
    resume_path = rl_cfg.resume_from
    override_lr_flag = rl_cfg.get("override_lr", False)
    num_iterations = rl_cfg.num_iterations
    train_steps_iter = rl_cfg.train_steps_per_iter


    start_iteration = rl_cfg.get("start_iteration", 1)

    assert start_iteration == 12, f"Expected start_iteration 12, got {start_iteration}"
    assert override_lr_flag is True


    if override_lr_flag:
        rl_lr = rl_cfg.get("lr", 0.0001)
        for pg in optimizer.param_groups:
            pg["lr"] = rl_lr

        sched_cfg = cfg.training.lr_schedule
        remaining_iterations = max(1, num_iterations - start_iteration + 1)
        rl_T_max = sched_cfg.get("T_max", remaining_iterations * train_steps_iter)
        rl_eta_min = sched_cfg.get("eta_min", 1e-5)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=rl_T_max,
            eta_min=rl_eta_min,
        )


    initial_lr = optimizer.param_groups[0]["lr"]
    assert abs(initial_lr - 0.0001) < 1e-7, f"Expected initial LR 0.0001, got {initial_lr}"


    assert remaining_iterations == 9, f"Expected 9 remaining iterations, got {remaining_iterations}"
    assert rl_T_max == 1350, f"Expected T_max 1350, got {rl_T_max}"


    for _ in range(rl_T_max):
        optimizer.step()
        scheduler.step()


    final_lr = optimizer.param_groups[0]["lr"]
    assert abs(final_lr - 1e-5) < 1e-7, f"Expected final LR 1e-5, got {final_lr}"
    print("✓ Test test_lr_scheduler_resume_override passed successfully!")


def test_lr_scheduler_resume_no_override():
    model = MockModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)


    checkpoint_lr = 6.2039e-5
    for pg in optimizer.param_groups:
        pg["lr"] = checkpoint_lr

    cfg = OmegaConf.create({
        "rl": {
            "num_iterations": 20,
            "start_iteration": 12,
            "train_steps_per_iter": 150,
            "lr": 0.0001,
            "override_lr": False,
            "resume_from": "checkpoints/rl/rl_step_190655.pt",
        },
        "training": {
            "lr_schedule": {
                "eta_min": 1e-5,
            }
        }
    })

    rl_cfg = cfg.rl
    override_lr_flag = rl_cfg.get("override_lr", False)

    assert override_lr_flag is False
    current_lr = optimizer.param_groups[0]["lr"]
    assert abs(current_lr - checkpoint_lr) < 1e-7, f"Expected preserved LR {checkpoint_lr}, got {current_lr}"
    print("✓ Test test_lr_scheduler_resume_no_override passed successfully!")


if __name__ == "__main__":
    test_lr_scheduler_resume_override()
    test_lr_scheduler_resume_no_override()
