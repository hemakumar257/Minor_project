import sys
sys.path.append('src')

import os
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast
import logging
import matplotlib.pyplot as plt

from model import HybridPPGEncoder, SimCLRModel
from augmentations import SimCLRAugmentor
from loss import NTXentLoss
from utils import setup_logging, get_device

setup_logging()
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class SSLDataset(Dataset):
    def __init__(self, processed_dir="data/processed", augmentor=None, max_samples=None):
        self.augmentor = augmentor
        self.signals = []
        
        if not os.path.exists(processed_dir):
            logging.error(f"Directory {processed_dir} not found")
            return

        for f in os.listdir(processed_dir):
            if f.endswith('.h5'):
                path = os.path.join(processed_dir, f)
                try:
                    with h5py.File(path, 'r') as hf:
                        for split in ['train', 'val']:
                            if split in hf:
                                data = hf[split]['signals'][:]
                                if len(data) > 0:
                                    self.signals.append(data)
                                    logging.info(f"Loaded {len(data)} from {f} ({split})")
                except Exception as e:
                    logging.error(f"Error reading {f}: {e}")
        
        if len(self.signals) > 0:
            self.signals = np.concatenate(self.signals, axis=0)
            if max_samples:
                self.signals = self.signals[:max_samples]
            logging.info(f"SSL dataset: {len(self.signals)} windows")
        else:
            self.signals = np.array([])

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        signal = self.signals[idx]  # numpy array (512,)
        signal_t = torch.from_numpy(signal).float()  # tensor (512,)
        
        # View 1: Add small noise
        xi = signal_t + torch.randn_like(signal_t) * 0.01
        
        # View 2: Add different noise + scale
        xj = (signal_t * (1.0 + torch.randn(1).item() * 0.05)) + torch.randn_like(signal_t) * 0.02
        
        # Ensure shape (1, 512)
        xi = xi.unsqueeze(0) if xi.ndim == 1 else xi
        xj = xj.unsqueeze(0) if xj.ndim == 1 else xj
        
        return xi, xj

# Configuration
config = {
    'batch_size': 32,
    'lr': 1e-3,
    'epochs': 50,
    'warmup_epochs': 5,
    'device': 'cpu'
}

logging.info(f"Config: {config}")

device = get_device()
logging.info(f"Using device: {device}")

# Dataset & Loader
augmentor = SimCLRAugmentor(p=0.6)
dataset = SSLDataset(augmentor=augmentor)

if len(dataset) == 0:
    logging.error("No data loaded!")
    exit(1)

loader = DataLoader(dataset, batch_size=config['batch_size'], shuffle=True, num_workers=0)
logging.info(f"Loader created: {len(loader)} batches")

# Model & Loss
encoder = HybridPPGEncoder()
model = SimCLRModel(encoder).to(device)
optimizer = optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'])
criterion = NTXentLoss(temperature=0.5, device=device)

scaler = GradScaler()
best_loss = float('inf')
history = []

logging.info("Starting SSL training...")

for epoch in range(1, config['epochs'] + 1):
    model.train()
    total_loss = 0
    
    for batch_idx, (xi, xj) in enumerate(loader):
        xi, xj = xi.to(device), xj.to(device)
        
        with autocast():
            _, zi = model(xi)
            _, zj = model(xj)
            loss = criterion(zi, zj)
        
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        
        total_loss += loss.item()
    
    avg_loss = total_loss / len(loader)
    history.append(avg_loss)
    logging.info(f"Epoch {epoch}/{config['epochs']} - Loss: {avg_loss:.4f}")
    
    scheduler.step()
    
    if avg_loss < best_loss:
        best_loss = avg_loss
        os.makedirs("models", exist_ok=True)
        torch.save(model.encoder.state_dict(), "models/pretrained_encoder.pt")
        logging.info(f"  ✓ Best model saved (loss: {best_loss:.4f})")

logging.info(f"\n✓ SSL Training Complete - Best Loss: {best_loss:.4f}")

# Plot loss curve
plt.figure(figsize=(10, 6))
plt.plot(history, label='Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('SSL Training Loss')
plt.legend()
plt.grid(True)
os.makedirs("evaluation", exist_ok=True)
plt.savefig("evaluation/ssl_loss_curve.png", dpi=100)
logging.info("Loss curve saved to evaluation/ssl_loss_curve.png")
plt.close()
