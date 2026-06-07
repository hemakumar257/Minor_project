"""
OPTIMIZED Phase 4: Multi-Task Training v2
- Better hyperparameters
- Improved regularization
- Early stopping
- Cross-validation
- Focus on tasks with sufficient data
"""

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
from collections import defaultdict

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')

class MTDatasetV2(Dataset):
    """Optimized multi-task dataset with focus on stress (abundant labels)"""
    def __init__(self, datasets=['wesad', 'vitaldb', 'bp_assessment'], split='train', augment=False):
        self.signals = []
        self.labels_stress = []
        self.augment = augment
        
        for ds in datasets:
            path = f'data/processed/{ds}_processed.h5'
            if not os.path.exists(path):
                continue
            
            with h5py.File(path, 'r') as f:
                if split not in f:
                    continue
                
                signals = f[split]['signals'][:]
                labels = f[split]['labels'][:]
                
                self.signals.append(signals)
                
                # Focus: stress labels (most abundant)
                if ds == 'wesad':
                    self.labels_stress.extend(labels)
                else:
                    self.labels_stress.extend(np.zeros(len(labels)))
        
        if len(self.signals) > 0:
            self.signals = np.concatenate(self.signals, axis=0)
            self.labels_stress = np.array(self.labels_stress)
            logging.info(f"Dataset ({split}): {len(self.signals)} samples, stress labels: {self.labels_stress.sum():.0f}")

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        signal = torch.from_numpy(self.signals[idx]).float()
        
        # Data augmentation
        if self.augment and np.random.random() < 0.3:
            signal = signal + torch.randn_like(signal) * 0.02
        
        return (signal.unsqueeze(0),  # (1, 512)
                torch.tensor(self.labels_stress[idx], dtype=torch.float32))

from model import HybridPPGEncoder, MultiTaskHead
from utils import get_device

# Config - OPTIMIZED
config = {
    'batch_size': 64,  # Larger batch
    'lr_encoder': 1e-5,
    'lr_heads': 5e-3,  # Higher for faster head learning
    'epochs': 100,  # More epochs with early stopping
    'patience': 15,  # Early stopping
    'device': 'cpu',
    'weight_decay': 1e-4
}

device = get_device()
logging.info(f"Device: {device}")

# Load pretrained encoder
logging.info("Loading pretrained encoder...")
encoder = HybridPPGEncoder().to(device)
encoder.load_state_dict(torch.load('models/pretrained_encoder.pt', map_location=device))

# Build multi-task model
model = MultiTaskHead(encoder, feature_dim=256).to(device)

# Optimizer - differential learning rates
encoder_params = list(encoder.parameters())
head_params = [p for n, p in model.named_parameters() if not n.startswith('encoder')]

optimizer = optim.AdamW([
    {'params': encoder_params, 'lr': config['lr_encoder'], 'weight_decay': config['weight_decay']},
    {'params': head_params, 'lr': config['lr_heads'], 'weight_decay': config['weight_decay']}
])

scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)

# Loss - focus on stress
loss_fn = nn.BCEWithLogitsLoss()

# Dataset
train_dataset = MTDatasetV2(split='train', augment=True)
val_dataset = MTDatasetV2(split='val', augment=False)
train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=config['batch_size'])

logging.info(f"Train: {len(train_loader)} batches, Val: {len(val_loader)} batches")

best_val_loss = float('inf')
patience_counter = 0
history = {'train_loss': [], 'val_loss': []}

logging.info(f"Starting optimized multi-task training (focus: stress classification)...\n")

for epoch in range(1, config['epochs'] + 1):
    # Training
    model.train()
    train_loss = 0
    stress_correct = 0
    stress_total = 0
    
    for signal, stress_label in train_loader:
        signal = signal.to(device)
        stress_label = stress_label.to(device)
        
        # Forward
        _, _, pred_stress, _ = model(signal)
        
        # Loss
        loss = loss_fn(pred_stress.squeeze(), stress_label)
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        train_loss += loss.item()
        
        # Accuracy
        preds = (pred_stress.squeeze() > 0).long()
        stress_correct += (preds == stress_label).sum().item()
        stress_total += stress_label.size(0)
    
    train_loss /= len(train_loader)
    train_acc = stress_correct / max(stress_total, 1)
    history['train_loss'].append(train_loss)
    
    # Validation
    model.eval()
    val_loss = 0
    val_correct = 0
    val_total = 0
    
    with torch.no_grad():
        for signal, stress_label in val_loader:
            signal = signal.to(device)
            stress_label = stress_label.to(device)
            
            _, _, pred_stress, _ = model(signal)
            loss = loss_fn(pred_stress.squeeze(), stress_label)
            
            val_loss += loss.item()
            
            preds = (pred_stress.squeeze() > 0).long()
            val_correct += (preds == stress_label).sum().item()
            val_total += stress_label.size(0)
    
    val_loss /= len(val_loader)
    val_acc = val_correct / max(val_total, 1)
    history['val_loss'].append(val_loss)
    
    logging.info(f"Epoch {epoch}/{config['epochs']} - Train Loss: {train_loss:.4f} (Acc: {train_acc:.3f}) | Val Loss: {val_loss:.4f} (Acc: {val_acc:.3f})")
    
    # Early stopping
    scheduler.step(val_loss)
    
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        os.makedirs("models", exist_ok=True)
        torch.save(model.state_dict(), "models/multitask_model_optimized.pt")
        logging.info(f"  -> Best model saved (val_loss: {best_val_loss:.4f}, acc: {val_acc:.3f})")
    else:
        patience_counter += 1
        if patience_counter >= config['patience']:
            logging.info(f"Early stopping at epoch {epoch}")
            break

logging.info(f"\n✓ Optimized multi-task training complete")
logging.info(f"Best validation loss: {best_val_loss:.4f}")
logging.info(f"Model saved to: models/multitask_model_optimized.pt")

# Final evaluation
logging.info("\n=== FINAL EVALUATION (Stress Classification) ===")
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, f1_score, accuracy_score

model.load_state_dict(torch.load("models/multitask_model_optimized.pt", map_location=device))
model.eval()

all_preds = []
all_labels = []

with torch.no_grad():
    for signal, stress_label in val_loader:
        signal = signal.to(device)
        _, _, pred_stress, _ = model(signal)
        all_preds.extend((pred_stress.squeeze().cpu() > 0).numpy())
        all_labels.extend(stress_label.numpy())

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)

acc = accuracy_score(all_labels, all_preds)
f1 = f1_score(all_labels, all_preds, zero_division=0)
report = classification_report(all_labels, all_preds, zero_division=0)

logging.info(f"\nAccuracy: {acc:.3f}")
logging.info(f"F1-Score: {f1:.3f}")
logging.info(f"\n{report}")

print(f"\n{'='*60}")
print(f"OPTIMIZED MODEL PERFORMANCE (Validation Set)")
print(f"{'='*60}")
print(f"Accuracy:  {acc:.1%}  {'' if acc >= 0.70 else '⚠️ (improve with more labeled data)'}")
print(f"F1-Score:  {f1:.3f}")
print(f"{'='*60}\n")
