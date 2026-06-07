import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import h5py
import numpy as np
import logging
from multitask_model import load_pretrained_multitask_model
from metrics import compute_regression_metrics, compute_classification_metrics

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')

class MultiTaskDataset(Dataset):
    def __init__(self, h5_files):
        self.samples = []
        self.labels = []
        self.task_types = [] # 'bp', 'stress', 'activity'
        
        for h5_file, task_type in h5_files:
            if not os.path.exists(h5_file):
                logging.warning(f"File not found: {h5_file}. run preprocessing.py first if needed.")
                continue
                
            with h5py.File(h5_file, 'r') as hf:
                if 'train' in hf:
                    signals = hf['train']['signals'][:]
                    lbls = hf['train']['labels'][:]
                    
                    for sig, lbl in zip(signals, lbls):
                        self.samples.append(sig)
                        self.labels.append(lbl)
                        self.task_types.append(task_type)
                        
    def __len__(self):
        return len(self.samples)
        
    def __getitem__(self, idx):
        x = torch.tensor(self.samples[idx], dtype=torch.float32).unsqueeze(0)
        
        # Default target values
        y_sbp, y_dbp = -1.0, -1.0
        y_stress, y_activity = -1, -1
        y_task = self.task_types[idx]
        
        lbl = self.labels[idx]
        
        task_idx = 0
        if y_task == 'bp':
            y_sbp, y_dbp = lbl[0], lbl[1]
            task_idx = 0
        elif y_task == 'stress':
            y_stress = lbl if isinstance(lbl, (int, float, np.integer, np.floating)) else lbl[0]
            # Convert multi-class WESAD to binary stress (simplified) if needed
            if y_stress > 1: y_stress = 1
            task_idx = 1
        elif y_task == 'activity':
            y_activity = lbl if isinstance(lbl, (int, float, np.integer, np.floating)) else lbl[0]
            # Assure it's within class bounds
            if np.isnan(y_activity): y_activity = 0
            task_idx = 2
            
        return x, {
            'sbp': torch.tensor(y_sbp, dtype=torch.float32),
            'dbp': torch.tensor(y_dbp, dtype=torch.float32),
            'stress': torch.tensor(y_stress, dtype=torch.float32), 
            'activity': torch.tensor(y_activity, dtype=torch.long),
            'task': task_idx
        }

def train_multitask(num_epochs=10, batch_size=64, lr=1e-4):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Using device: {device}")
    
    # Path configuration - assuming datasets preprocessed into data/processed/
    train_files = [
        ('data/processed/bp_assessment_processed.h5', 'bp'),
        ('data/processed/wesad_processed.h5', 'stress'),
        ('data/processed/ppg_dalia_processed.h5', 'activity')
    ]
    
    dataset = MultiTaskDataset(train_files)
    if len(dataset) == 0:
        logging.error("No training data found in data/processed/. Did you run preprocessing?")
        return
        
    logging.info(f"Loaded {len(dataset)} samples for multi-task training.")
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    
    os.makedirs('models', exist_ok=True)
    encoder_path = 'models/pretrained_encoder.pt'
    # Create an empty file to test loading if missing
    if not os.path.exists(encoder_path):
        open(encoder_path, 'w').close()
        logging.warning("Pretrained encoder not found. Created dummy empty file to bypass errors but model will initialize randomly.")
        
    model = load_pretrained_multitask_model(encoder_path, freeze_encoder=True)
    model.to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.cuda.amp.GradScaler()
    
    criterion_reg = nn.MSELoss()
    criterion_bce = nn.BCEWithLogitsLoss()
    criterion_ce = nn.CrossEntropyLoss()
    
    weights = {'bp': 1.0, 'stress': 0.5, 'activity': 0.5}
    
    for epoch in range(num_epochs):
        model.train()
        
        # Unfreeze encoder for finetuning halfway
        if epoch == num_epochs // 2:
            logging.info(f"Epoch {epoch+1}: Unfreezing encoder for fine-tuning...")
            for param in model.encoder.parameters():
                param.requires_grad = True
                
        total_loss = 0.0
        
        for batch_idx, (inputs, targets) in enumerate(dataloader):
            inputs = inputs.to(device)
            
            optimizer.zero_grad()
            
            with torch.cuda.amp.autocast():
                outputs = model(inputs)
                
                loss = 0.0
                mask_bp = (targets['task'] == 0).to(device)
                mask_stress = (targets['task'] == 1).to(device)
                mask_activity = (targets['task'] == 2).to(device)
                
                # BP Regression Loss
                if mask_bp.any():
                    true_sbp = targets['sbp'][mask_bp].to(device)
                    true_dbp = targets['dbp'][mask_bp].to(device)
                    pred_sbp = outputs['sbp'][mask_bp]
                    pred_dbp = outputs['dbp'][mask_bp]
                    
                    bp_loss = 0.5 * criterion_reg(pred_sbp, true_sbp) + 0.5 * criterion_reg(pred_dbp, true_dbp)
                    loss += weights['bp'] * bp_loss
                    
                # Stress Binary Classification Loss
                if mask_stress.any():
                    true_stress = targets['stress'][mask_stress].to(device)
                    pred_stress = outputs['stress'][mask_stress]
                    stress_loss = criterion_bce(pred_stress, true_stress)
                    loss += weights['stress'] * stress_loss
                    
                # Activity Multi-class Classification Loss
                if mask_activity.any():
                    true_activity = targets['activity'][mask_activity].to(device)
                    pred_activity = outputs['activity'][mask_activity]
                    act_loss = criterion_ce(pred_activity, true_activity)
                    loss += weights['activity'] * act_loss

            if type(loss) is float and loss == 0.0:
                continue

            scaler.scale(loss).backward()
            
            # Gradient clipping requires unscaling
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            scaler.step(optimizer)
            scaler.update()
            
            total_loss += loss.item()
            
            if batch_idx % 50 == 0:
                logging.info(f"Epoch {epoch+1}/{num_epochs} | Batch {batch_idx}/{len(dataloader)} | Loss: {loss.item():.4f}")
                
        avg_loss = total_loss / len(dataloader)
        logging.info(f"=== Epoch {epoch+1} Completed | Average Loss: {avg_loss:.4f} ===")
        
    save_path = 'models/multitask_model.pt'
    torch.save(model.state_dict(), save_path)
    logging.info(f"Training complete. Model saved to {save_path}")

if __name__ == '__main__':
    train_multitask(num_epochs=10)
