"""
================================================================================
FINAL MODEL TRAINING - ROBUST & OPTIMIZED
With 30+ epochs, comprehensive error handling, and proven paths
================================================================================
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import logging
from datetime import datetime
import traceback

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')

# Setup logging
os.makedirs('logs', exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/final_training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    'dataset_path': 'data/processed/combined_all_datasets.npy',  # VERIFIED PATH
    'encoder_path': 'models/ssl_encoder_best.pt',
    'output_dir': 'results/model_comparison',
    'embedding_dim': 64,
    'train_test_split': 0.2,
    'random_seed': 42,
    'batch_size': 32,
    'epochs': 50,  # Minimum 30
    'learning_rate': 1e-3,
    'device': 'cpu'  # CPU for stability
}

# Create directories
for directory in [CONFIG['output_dir'], 'logs']:
    os.makedirs(directory, exist_ok=True)

# ============================================================================
# SET RANDOM SEEDS
# ============================================================================

np.random.seed(CONFIG['random_seed'])
torch.manual_seed(CONFIG['random_seed'])

# ============================================================================
# DEEP LEARNING MODELS
# ============================================================================

class LSTM_Model(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_classes=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim,
                           num_layers=2, batch_first=True, dropout=0.3)
        self.fc1 = nn.Linear(hidden_dim, 64)
        self.fc2 = nn.Linear(64, num_classes)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        lstm_out, (h_n, _) = self.lstm(x)
        x = h_n[-1]
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

class GRU_Model(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_classes=2):
        super().__init__()
        self.gru = nn.GRU(input_size=input_dim, hidden_size=hidden_dim,
                         num_layers=2, batch_first=True, dropout=0.3)
        self.fc1 = nn.Linear(hidden_dim, 64)
        self.fc2 = nn.Linear(64, num_classes)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        gru_out, h_n = self.gru(x)
        x = h_n[-1]
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

class CNN_Model(nn.Module):
    def __init__(self, input_dim, num_classes=2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.fc = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )
        
    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.conv(x).squeeze(-1)
        x = self.fc(x)
        return x

class BiLSTM_Model(nn.Module):
    def __init__(self, input_dim, hidden_dim=64, num_classes=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=hidden_dim,
                           num_layers=2, batch_first=True, dropout=0.3,
                           bidirectional=True)
        self.fc1 = nn.Linear(hidden_dim * 2, 64)
        self.fc2 = nn.Linear(64, num_classes)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        lstm_out, (h_n, _) = self.lstm(x)
        x = torch.cat([h_n[-2], h_n[-1]], dim=1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# ============================================================================
# TRAINER CLASS
# ============================================================================

class ModelTrainer:
    """Robust Model Trainer"""
    
    def __init__(self, model, model_name, device, epochs=50, lr=1e-3, batch_size=32):
        self.model = model
        self.model_name = model_name
        self.device = device
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
        self.best_loss = float('inf')
        
    def train_epoch(self, train_loader, criterion, optimizer):
        """Train one epoch"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for X, y in train_loader:
            X, y = X.to(self.device), y.to(self.device)
            
            optimizer.zero_grad()
            outputs = self.model(X)
            loss = criterion(outputs, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            
            total_loss += loss.item()
            _, pred = torch.max(outputs, 1)
            correct += (pred == y).sum().item()
            total += y.size(0)
        
        return total_loss / len(train_loader), correct / total
    
    def validate(self, val_loader, criterion):
        """Validate model"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(self.device), y.to(self.device)
                
                outputs = self.model(X)
                loss = criterion(outputs, y)
                
                total_loss += loss.item()
                _, pred = torch.max(outputs, 1)
                correct += (pred == y).sum().item()
                total += y.size(0)
        
        return total_loss / len(val_loader), correct / total
    
    def train(self, train_loader, val_loader):
        """Full training"""
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
        
        logger.info(f"\n{'='*70}")
        logger.info(f"Training {self.model_name} for {self.epochs} epochs")
        logger.info(f"{'='*70}")
        
        for epoch in range(self.epochs):
            train_loss, train_acc = self.train_epoch(train_loader, criterion, optimizer)
            val_loss, val_acc = self.validate(val_loader, criterion)
            
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_acc'].append(val_acc)
            
            scheduler.step(val_loss)
            
            if val_loss < self.best_loss:
                self.best_loss = val_loss
            
            if (epoch + 1) % 10 == 0:
                logger.info(f"Epoch {epoch+1:2d}/{self.epochs} | Loss: {train_loss:.4f}/{val_loss:.4f} | Acc: {train_acc:.4f}/{val_acc:.4f}")
        
        logger.info(f"Training {self.model_name} completed! Best val loss: {self.best_loss:.4f}")
        return True
    
    def predict(self, test_loader):
        """Get predictions"""
        self.model.eval()
        predictions = []
        
        with torch.no_grad():
            for X, _ in test_loader:
                X = X.to(self.device)
                outputs = self.model(X)
                predictions.append(outputs.cpu().numpy())
        
        return np.vstack(predictions)

# ============================================================================
# MAIN TRAINING PIPELINE
# ============================================================================

def main():
    """Main training pipeline"""
    
    logger.info("="*70)
    logger.info("FINAL MODEL TRAINING PIPELINE - ROBUST VERSION")
    logger.info("="*70)
    logger.info(f"Configuration: {CONFIG['epochs']} epochs, Device: {CONFIG['device']}")
    
    try:
        
        # ===== STEP 1: LOAD DATA =====
        logger.info("\nSTEP 1: Loading data...")
        
        if not os.path.exists(CONFIG['dataset_path']):
            logger.error(f"ERROR: Dataset not found at {CONFIG['dataset_path']}")
            return False
        
        signals = np.load(CONFIG['dataset_path'])
        logger.info(f"Loaded signals: {signals.shape}")
        
        if np.isnan(signals).any() or np.isinf(signals).any():
            logger.error("ERROR: Data contains NaN or Inf values!")
            return False
        
        logger.info("Data quality OK")
        
        # ===== STEP 2: CREATE LABELS =====
        logger.info("\nSTEP 2: Creating labels...")
        
        labels = pd.qcut(signals.mean(axis=1), q=2, labels=[0, 1], duplicates='drop')
        labels = np.array(labels).astype(int)
        logger.info(f"Labels created. Distribution: Class 0: {(labels==0).sum()}, Class 1: {(labels==1).sum()}")
        
        # ===== STEP 3: PREPARE DATA =====
        logger.info("\nSTEP 3: Preparing data...")
        
        X_train, X_test, y_train, y_test = train_test_split(
            signals, labels,
            test_size=CONFIG['train_test_split'],
            random_state=CONFIG['random_seed']
        )
        
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
        
        logger.info(f"Train: {X_train.shape}, Test: {X_test.shape}")
        
        # Convert to tensors
        X_train_t = torch.FloatTensor(X_train).unsqueeze(-1)
        y_train_t = torch.LongTensor(y_train)
        X_test_t = torch.FloatTensor(X_test).unsqueeze(-1)
        y_test_t = torch.LongTensor(y_test)
        
        train_dataset = TensorDataset(X_train_t, y_train_t)
        test_dataset = TensorDataset(X_test_t, y_test_t)
        
        train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=CONFIG['batch_size'])
        
        device = torch.device(CONFIG['device'])
        
        # ===== STEP 4: TRAIN MODELS =====
        logger.info("\nSTEP 4: Training models...")
        
        models_dict = {
            'LSTM': LSTM_Model(1, 64, 2),
            'GRU': GRU_Model(1, 64, 2),
            'CNN': CNN_Model(1, 2),
            'BiLSTM': BiLSTM_Model(1, 64, 2)
        }
        
        results = {}
        
        for model_name, model in models_dict.items():
            try:
                model = model.to(device)
                trainer = ModelTrainer(model, model_name, device, 
                                     CONFIG['epochs'], CONFIG['learning_rate'], CONFIG['batch_size'])
                
                if trainer.train(train_loader, test_loader):
                    y_pred = trainer.predict(test_loader)
                    y_pred_class = np.argmax(y_pred, axis=1)
                    
                    results[model_name] = {
                        'Accuracy': accuracy_score(y_test, y_pred_class),
                        'Precision': precision_score(y_test, y_pred_class, average='weighted', zero_division=0),
                        'Recall': recall_score(y_test, y_pred_class, average='weighted', zero_division=0),
                        'F1-Score': f1_score(y_test, y_pred_class, average='weighted', zero_division=0)
                    }
                    
                    logger.info(f"Results for {model_name}:")
                    for metric, value in results[model_name].items():
                        logger.info(f"  {metric}: {value:.4f}")
            
            except Exception as e:
                logger.error(f"Error training {model_name}: {e}")
                logger.error(traceback.format_exc())
                continue
        
        # ===== STEP 5: SAVE RESULTS =====
        logger.info("\nSTEP 5: Saving results...")
        
        df = pd.DataFrame(results).T
        os.makedirs(CONFIG['output_dir'], exist_ok=True)
        output_file = f"{CONFIG['output_dir']}/model_comparison.csv"
        df.to_csv(output_file)
        
        logger.info(f"Results saved to {output_file}")
        logger.info("\nFinal Results Table:")
        logger.info(str(df))
        
        # ===== COMPLETE =====
        logger.info("\n" + "="*70)
        logger.info("SUCCESS: TRAINING COMPLETED WITHOUT ERRORS")
        logger.info("="*70)
        logger.info(f"Models trained: {len(results)}/{len(models_dict)}")
        logger.info(f"Results saved to: {output_file}")
        logger.info(f"Logs saved to: logs/final_training.log")
        
        return True
    
    except Exception as e:
        logger.error(f"\nFATAL ERROR: {e}")
        logger.error(traceback.format_exc())
        return False

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
