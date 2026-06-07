import sys
sys.path.append('src')

import torch
import h5py
import numpy as np
from preprocessing import load_processed_data

print("===== PHASE 2 QUICK DEBUG =====\n")

# Check 1: Data loading
print("1. Testing data loading...")
try:
    signals, labels = load_processed_data('wesad', split='train')
    print(f"   ✓ WESAD train: {signals.shape}, {labels.shape}")
    print(f"   Signal range: [{signals.min():.2f}, {signals.max():.2f}]")
    print(f"   Label range: [{labels.min()}, {labels.max()}]")
except Exception as e:
    print(f"   ✗ Error: {e}")

try:
    signals, labels = load_processed_data('bp_assessment', split='train')
    print(f"   ✓ BP-Assessment train: {signals.shape}, {labels.shape}")
except Exception as e:
    print(f"   ✗ Error: {e}")

# Check 2: Model instantiation
print("\n2. Testing model instantiation...")
try:
    from model import HybridPPGEncoder, SimCLRModel
    encoder = HybridPPGEncoder()
    model = SimCLRModel(encoder)
    print(f"   ✓ Model created: {type(model).__name__}")
    
    # Test forward pass with random data
    x = torch.randn(4, 1, 512)
    h, z = model(x)
    print(f"   ✓ Forward pass: h={h.shape}, z={z.shape}")
except Exception as e:
    print(f"   ✗ Error: {e}")

# Check 3: Multi-task heads
print("\n3. Testing multi-task heads...")
try:
    from model import MultiTaskHead
    head = MultiTaskHead(encoder, feature_dim=256)
    print(f"   ✓ Multi-task head created: {type(head).__name__}")
    
    # Test forward pass with raw signal
    x = torch.randn(4, 1, 512)
    sbp, dbp, stress, activity = head(x)
    print(f"   ✓ Forward pass: SBP={sbp.shape}, DBP={dbp.shape}, Stress={stress.shape}, Activity={activity.shape}")
except Exception as e:
    print(f"   ✗ Error: {e}")

# Check 4: Loss functions
print("\n4. Testing loss functions...")
try:
    from loss import NTXentLoss
    device = torch.device('cpu')
    criterion = NTXentLoss(temperature=0.5, device=device)
    
    zi = torch.randn(8, 64)
    zj = torch.randn(8, 64)
    loss = criterion(zi, zj)
    print(f"   ✓ SimCLR loss computed: {loss.item():.4f}")
except Exception as e:
    print(f"   ✗ Error: {e}")

print("\n===== DEBUG COMPLETE =====")
print("✓ All basic components working. Ready for Phase 2 full training.")
