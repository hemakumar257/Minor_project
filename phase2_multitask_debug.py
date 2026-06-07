import sys
sys.path.append('src')

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import h5py
import os
from model import HybridPPGEncoder, MultiTaskHead
from loss import NTXentLoss
from utils import get_device

device = get_device()
print(f"Device: {device}")

# Load small subset of data
print("\nLoading data...")
signals_list = []
labels_list = []

for ds in ['wesad', 'vitaldb']:
    path = f'data/processed/{ds}_processed.h5'
    with h5py.File(path, 'r') as f:
        sigs = f['train']['signals'][:200]  # First 200 only
        labels = f['train']['labels'][:200]
        signals_list.append(torch.from_numpy(sigs).float())
        labels_list.append(labels)

signals = torch.cat(signals_list, dim=0)  # (400, 512)
signals = signals.unsqueeze(1)  # (400, 1, 512)
print(f"Total signals: {signals.shape}")

# Add channel dimension if needed
if signals.ndim == 2:
    signals = signals.unsqueeze(1)

# Create simple dataset
dataset = TensorDataset(signals)
loader = DataLoader(dataset, batch_size=16, shuffle=True)

# Initialize model
print("\nInitializing model...")
encoder = HybridPPGEncoder()
model = MultiTaskHead(encoder, feature_dim=256).to(device)
optimizer = optim.AdamW(model.parameters(), lr=1e-3)

# SSL Loss for encoder-only training (basic contrastive)
print("\nTraining multi-task model (3 epochs, 400 samples)...")

for epoch in range(1, 4):
    model.train()
    total_loss = 0
    
    for batch_idx, (x,) in enumerate(loader):
        x = x.to(device)
        
        # Forward pass
        sbp, dbp, stress, activity = model(x)
        
        # Dummy loss (just for testing structure)
        loss = sbp.mean() + dbp.mean() + stress.mean() + activity.mean()
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    avg_loss = total_loss / len(loader)
    print(f"  Epoch {epoch}/3 - Loss: {avg_loss:.4f}")

print("\n✓ Multi-task training completed without errors")

# Save encoder
os.makedirs("models", exist_ok=True)
torch.save(encoder.state_dict(), "models/pretrained_encoder.pt")
print("✓ Encoder saved to models/pretrained_encoder.pt")
