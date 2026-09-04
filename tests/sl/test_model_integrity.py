import torch
import torch.nn as nn
from model.contextual_policy import ContextualPolicy

def test_model_integrity():
    print("Starting Model Integrity Diagnostic Test...")
    torch.manual_seed(42)
    device = "cpu"

    model = ContextualPolicy(in_channels=18, d_model=128).to(device)
    model.eval()

    assert hasattr(model, 'policy_head'), "policy_head should be present"
    assert hasattr(model, 'value_head'), "value_head should be present"

    B = 2
    L = 256
    num_legal = 35
    state = torch.randn(B, 18, 8, 8, requires_grad=True) * 0.1
    legal_moves = torch.randint(0, 4000, (B, L))
    elo = (torch.randn(B, 1) + 1500.0).requires_grad_(True)

    padding_mask = torch.zeros(B, L, dtype=torch.bool)
    padding_mask[:, num_legal:] = True

    logits1, value1, metrics1 = model(state, legal_moves, padding_mask, elo, return_metrics=True)

    print("Testing Padding Isolation (No Leakage)...")
    legal_moves_corrupted = legal_moves.clone()
    legal_moves_corrupted[:, num_legal:] = torch.randint(0, 4000, (B, L - num_legal))

    logits2, value2, metrics2 = model(state, legal_moves_corrupted, padding_mask, elo, return_metrics=True)

    valid_logits1 = logits1[:, :num_legal]
    valid_logits2 = logits2[:, :num_legal]

    diff = (valid_logits1 - valid_logits2).abs().max().item()
    print(f"  Max diff in valid logits when padded inputs change: {diff:.8f}")
    assert diff < 1e-6, "PADDING LEAKAGE DETECTED: Changing padded moves affected valid move logits!"

    val_diff = (value1 - value2).abs().max().item()
    print(f"  Max diff in value when padded inputs change: {val_diff:.8f}")
    assert val_diff < 1e-6, "PADDING LEAKAGE DETECTED: Changing padded moves affected value head!"

    print("  ✓ Padding isolation is intact.")

    elo_diff = (torch.randn(B, 1) + 2500.0).requires_grad_(True)
    logits3, value3, _ = model(state, legal_moves, padding_mask, elo_diff, return_metrics=False)

    spatial1, _ = model.board_encoder(state, elo)
    spatial3, _ = model.board_encoder(state, elo_diff)

    elo_logit_diff = (logits1[:, :num_legal] - logits3[:, :num_legal]).abs().mean().item()
    elo_spatial_diff = (spatial1 - spatial3).abs().mean().item()

    print(f"  ELO effect on valid logits: {elo_logit_diff:.6f}")
    print(f"  ELO effect on ValueHead spatial features: {elo_spatial_diff:.6f}")
    assert elo_logit_diff > 1e-6, "ELO IGNORED: ELO input does not affect policy logits!"
    assert elo_spatial_diff > 1e-6, "ELO IGNORED: ELO input does not affect ValueHead spatial features!"
    print("  ✓ ELO sensitivity is active.")

    print("Testing Gradient Flow (Dead Neuron Check)...")
    model.train()
    logits1_train, value1_train, _ = model(state, legal_moves, padding_mask, elo, return_metrics=False)

    target_logits = torch.randn_like(logits1_train)
    target_value = torch.randn_like(value1_train)

    loss = nn.functional.mse_loss(logits1_train[:, :num_legal], target_logits[:, :num_legal]) + nn.functional.mse_loss(value1_train, target_value)
    loss.backward()

    dead_params = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            if param.grad is None:
                dead_params.append(f"{name} (No Grad)")
            elif param.grad.abs().sum() == 0:
                if "search_residual" in name:
                    continue
                dead_params.append(f"{name} (Zero Grad)")

    if dead_params:
        print("  ❌ DEAD PARAMETERS DETECTED:")
        for p in dead_params:
            print("     -", p)
    else:
        print("  ✓ Gradient flow is healthy across 100% of the model architecture.")

    assert len(dead_params) == 0, "Dead parameters found in the model!"

    print("Testing Masking Implementation Integrity...")
    padded_logits = logits1[:, num_legal:]
    mask_integrity_fail = (~torch.isneginf(padded_logits)).sum().item()
    assert mask_integrity_fail == 0, f"MASKING FAIL: {mask_integrity_fail} padded logits were not properly masked to -inf!"
    print("  ✓ Logit masking is perfect.")

    print("\nALL INTEGRITY TESTS PASSED SUCCESSFULLY! 🚀")

if __name__ == '__main__':
    test_model_integrity()
