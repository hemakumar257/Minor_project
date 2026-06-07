import sys
sys.path.append('src')

import os
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import logging
import matplotlib.pyplot as plt
from collections import defaultdict

from model import HybridPPGEncoder, MultiTaskHead
from utils import setup_logging, get_device

setup_logging()

class MTDataset(Dataset):
    """Multi-task dataset loader from HDF5."""
    def __init__(self, datasets=['wesad', 'vitaldb', 'bp_assessment'], split='train'):
        self.signals = []
        self.labels_sbp = []
        self.labels_dbp = []
        self.labels_stress = []
        self.labels_activity = []
        
        for ds in datasets:
            path = f'data/processed/{ds}_processed.h5'
            if not os.path.exists(path):
                logging.warning(f"Dataset {path} not found")
                continue
            
            with h5py.File(path, 'r') as f:
                if split not in f:
                    logging.warning(f"{split} split not in {ds}")
                    continue
                
                signals = f[split]['signals'][:]
                labels = f[split]['labels'][:]
                
                self.signals.append(signals)
                logging.info(f"Loaded {ds} ({split}): {signals.shape}")
                
                # Parse labels based on dataset
                if ds == 'bp_assessment':
                    self.labels_sbp.extend(labels[:, 0])
                    self.labels_dbp.extend(labels[:, 1])
                    self.labels_stress.extend(np.zeros(len(labels)))
                    self.labels_activity.extend(np.zeros(len(labels)))
                elif ds == 'wesad':
                    self.labels_sbp.extend(np.zeros(len(labels)))
                    self.labels_dbp.extend(np.zeros(len(labels)))
                    self.labels_stress.extend(labels)
                    self.labels_activity.extend(np.zeros(len(labels)))
                else:  # vitaldb
                    self.labels_sbp.extend(np.zeros(len(labels)))
                    self.labels_dbp.extend(np.zeros(len(labels)))
                    self.labels_stress.extend(np.zeros(len(labels)))
                    self.labels_activity.extend(labels)
        
        if len(self.signals) > 0:
            self.signals = np.concatenate(self.signals, axis=0)
            self.labels_sbp = np.array(self.labels_sbp)
            self.labels_dbp = np.array(self.labels_dbp)
            self.labels_stress = np.array(self.labels_stress)
            self.labels_activity = np.array(self.labels_activity)
            logging.info(f"Total samples: {len(self.signals)}")
        else:
            raise ValueError("No data loaded!")

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        signal = torch.from_numpy(self.signals[idx]).float().unsqueeze(0)  # (1, 512)
        return (signal,
                torch.tensor(self.labels_sbp[idx], dtype=torch.float32),
                torch.tensor(self.labels_dbp[idx], dtype=torch.float32),
                torch.tensor(self.labels_stress[idx], dtype=torch.float32),
                torch.tensor(self.labels_activity[idx], dtype=torch.long))

# Config
config = {
    'batch_size': 16,
    'lr_encoder': 1e-5,
    'lr_heads': 1e-3,
    'epochs': 50,
    'device': 'cpu'
}

device = get_device()
logging.info(f"Device: {device}")

# Load pretrained encoder
logging.info("Loading pretrained encoder...")
encoder = HybridPPGEncoder().to(device)
encoder.load_state_dict(torch.load('models/pretrained_encoder.pt', map_location=device))

# Build multi-task model
model = MultiTaskHead(encoder, feature_dim=256).to(device)

# Separate optimizer for encoder and heads
encoder_params = list(encoder.parameters())
head_params = [p for n, p in model.named_parameters() if not n.startswith('encoder')]

optimizer = optim.AdamW([
    {'params': encoder_params, 'lr': config['lr_encoder']},
    {'params': head_params, 'lr': config['lr_heads']}
], weight_decay=1e-4)

scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'])

# Losses
mse_loss = nn.MSELoss(reduction='none')
bce_loss = nn.BCEWithLogitsLoss(reduction='none')
ce_loss = nn.CrossEntropyLoss(reduction='none')
loss_weights = {'sbp': 1.0, 'dbp': 1.0, 'stress': 0.5, 'activity': 0.5}

# Dataset
train_dataset = MTDataset(split='train')
val_dataset = MTDataset(split='val')
train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=config['batch_size'])

logging.info(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

history = defaultdict(list)

logging.info("Starting multi-task training...")

for epoch in range(1, config['epochs'] + 1):
    model.train()
    losses = defaultdict(float)
    
    for x, sbp, dbp, stress, activity in train_loader:
        x = x.to(device)
        sbp, dbp, stress, activity = sbp.to(device), dbp.to(device), stress.to(device), activity.to(device)
        
        # Forward
        pred_sbp, pred_dbp, pred_stress, pred_activity = model(x)
        
        # Compute losses
        loss_sbp = mse_loss(pred_sbp.squeeze(), sbp).mean() if sbp.abs().sum() > 0 else torch.tensor(0.0)
        loss_dbp = mse_loss(pred_dbp.squeeze(), dbp).mean() if dbp.abs().sum() > 0 else torch.tensor(0.0)
        loss_stress = bce_loss(pred_stress.squeeze(), stress).mean() if stress.abs().sum() > 0 else torch.tensor(0.0)
        loss_activity = ce_loss(pred_activity, activity).mean() if activity.sum() > 0 else torch.tensor(0.0)
        
        total_loss = (loss_weights['sbp'] * loss_sbp + 
                      loss_weights['dbp'] * loss_dbp +
                      loss_weights['stress'] * loss_stress +
                      loss_weights['activity'] * loss_activity)
        
        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        losses['sbp'] += loss_sbp.item()
        losses['dbp'] += loss_dbp.item()
        losses['stress'] += loss_stress.item()
        losses['activity'] += loss_activity.item()
        losses['total'] += total_loss.item()
    
    # Average losses
    for k in losses:
        losses[k] /= len(train_loader)
    
    logging.info(f"Epoch {epoch}/{config['epochs']} - Total: {losses['total']:.4f} | SBP: {losses['sbp']:.4f} | DBP: {losses['dbp']:.4f} | Stress: {losses['stress']:.4f} | Activity: {losses['activity']:.4f}")
    
    for k, v in losses.items():
        history[k].append(v)
    
    scheduler.step()

logging.info("\n✓ Multi-task training complete")

# Save model
torch.save(model.state_dict(), "models/multitask_model.pt")
logging.info("✓ Model saved to models/multitask_model.pt")

# Plot losses
plt.figure(figsize=(12, 6))
for task in ['sbp', 'dbp', 'stress', 'activity']:
    plt.plot(history[task], label=task, alpha=0.7)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Multi-task Training Loss')
plt.legend()
plt.grid(True)
os.makedirs("evaluation", exist_ok=True)
plt.savefig("evaluation/multitask_loss_curve.png", dpi=100)
logging.info("Loss plot saved to evaluation/multitask_loss_curve.png")
plt.close()
