"""
Phase 8: Final Evaluation on Test Set
"""

import sys
sys.path.append('src')

import os
import h5py
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, f1_score, accuracy_score
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO)

from model import HybridPPGEncoder, MultiTaskHead

# Collect test data manually
print("Loading test data...")
all_signals = []
all_labels_stress = []

for ds in ['wesad']:
    path = f'data/processed/{ds}_processed.h5'
    if not os.path.exists(path):
        logging.warning(f"{path} not found")
        continue
    with h5py.File(path, 'r') as f:
        if 'test' in f:
            signals = f['test']['signals'][:]
            labels = f['test']['labels'][:]
            all_signals.append(signals)
            all_labels_stress.extend(labels)

if len(all_signals) == 0:
    logging.error("No test data found!")
    exit(1)

signals = np.concatenate(all_signals, axis=0)
labels_stress = np.array(all_labels_stress)

print(f"Test set: {len(signals)} samples")

# Load model
device = torch.device('cpu')
encoder = HybridPPGEncoder().to(device)
encoder.load_state_dict(torch.load('models/pretrained_encoder.pt', map_location=device))

model = MultiTaskHead(encoder, feature_dim=256).to(device)
if os.path.exists('models/multitask_model.pt'):
    model.load_state_dict(torch.load('models/multitask_model.pt', map_location=device))

model.eval()

# Predict
preds_stress = []
true_stress = []

with torch.no_grad():
    for signal in signals:
        signal_t = torch.from_numpy(signal).float().unsqueeze(0).unsqueeze(0).to(device)
        _, _, pred_stress, _ = model(signal_t)
        preds_stress.append(int(pred_stress.item() > 0))
        true_stress.append(labels_stress[len(preds_stress)-1])

f1 = f1_score(true_stress, preds_stress, zero_division=0)
acc = accuracy_score(true_stress, preds_stress)

print(f"\nStress Classification:")
print(f"  F1-Score: {f1:.3f}")
print(f"  Accuracy: {acc:.3f}")

results = pd.DataFrame({
    'Task': ['Stress Classification'],
    'F1-Score': [f1],
    'Accuracy': [acc]
})

os.makedirs("results", exist_ok=True)
results.to_csv("results/final_metrics.csv", index=False)
logging.info("✓ Results saved to results/final_metrics.csv")
