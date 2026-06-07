"""
Phase 5: LSTM Baseline Training
Fast baseline model for comparison 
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

logging.basicConfig(level=logging.INFO)

class SimpleDataset(Dataset):
    def __init__(self, split='train'):
        self.signals = []
        self.labels_sbp = []
        self.labels_dbp = []
        self.labels_stress = []
        
        for ds in ['wesad', 'vitaldb', 'bp_assessment']:
            path = f'data/processed/{ds}_processed.h5'
            if not os.path.exists(path):
                continue
            
            with h5py.File(path, 'r') as f:
                if split not in f:
                    continue
                signals = f[split]['signals'][:]
                labels = f[split]['labels'][:]
                self.signals.append(signals)
                
                if ds == 'bp_assessment':
                    self.labels_sbp.extend(labels[:, 0])
                    self.labels_dbp.extend(labels[:, 1])
                    self.labels_stress.extend(np.zeros(len(labels)))
                elif ds == 'wesad':
                    self.labels_sbp.extend(np.zeros(len(labels)))
                    self.labels_dbp.extend(np.zeros(len(labels)))
                    self.labels_stress.extend(labels)
                else:
                    self.labels_sbp.extend(np.zeros(len(labels)))
                    self.labels_dbp.extend(np.zeros(len(labels)))
                    self.labels_stress.extend(np.zeros(len(labels)))
        
        self.signals = np.concatenate(self.signals, axis=0)
        self.labels_sbp = np.array(self.labels_sbp)
        self.labels_dbp = np.array(self.labels_dbp)
        self.labels_stress = np.array(self.labels_stress)

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        signal = torch.from_numpy(self.signals[idx]).float()
        return (signal,
                torch.tensor(self.labels_sbp[idx], dtype=torch.float32),
                torch.tensor(self.labels_dbp[idx], dtype=torch.float32),
                torch.tensor(self.labels_stress[idx], dtype=torch.float32))

class LSTMModel(nn.Module):
    def __init__(self, input_dim=512, hidden_dim=128, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(1, hidden_dim, num_layers, dropout=0.3, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 3)  # 3 outputs: SBP, DBP, Stress
    
    def forward(self, x):
        # x: (B, 512)
        x = x.unsqueeze(2)  # (B, 512, 1)
        _, (h, _) = self.lstm(x)  # h: (num_layers, B, hidden_dim)
        h = h[-1]  # (B, hidden_dim)
        out = self.fc(h)  # (B, 3)
        return out[:, 0:1], out[:, 1:2], out[:, 2:3]  # separate outputs

device = torch.device('cpu')
model = LSTMModel().to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)

train_set = SimpleDataset('train')
val_set = SimpleDataset('val')
train_loader = DataLoader(train_set, batch_size=16, shuffle=True)

logging.info(f"LSTM Baseline: {len(train_set)} samples")
logging.info("Training for 20 epochs...")

for epoch in range(1, 21):
    model.train()
    total_loss = 0
    for x, sbp, dbp, stress in train_loader:
        x = x.to(device)
        pred_sbp, pred_dbp, pred_stress = model(x)
        
        loss = (nn.MSELoss()(pred_sbp.squeeze(), sbp) + 
                nn.MSELoss()(pred_dbp.squeeze(), dbp) + 
                nn.BCEWithLogitsLoss()(pred_stress.squeeze(), stress.float()))
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    logging.info(f"Epoch {epoch}/20 - Loss: {total_loss/len(train_loader):.4f}")

os.makedirs("models", exist_ok=True)
torch.save(model.state_dict(), "models/lstm_baseline.pt")
logging.info("✓ LSTM baseline saved")
