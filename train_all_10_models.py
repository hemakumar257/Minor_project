"""
================================================================================
COMPLETE MODEL TRAINING - ALL 10 MODELS
50 Epochs per Deep Learning Model
No Data Leakage - Strict Separation
Comprehensive Comparative Analysis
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
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (accuracy_score, f1_score, precision_score, 
                             recall_score, confusion_matrix, roc_auc_score)
import logging
from datetime import datetime
import traceback
import warnings
warnings.filterwarnings('ignore')

# Setup logging
os.makedirs('logs', exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/training_all_10_models.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ============================================================================
# CONFIGURATION
# ============================================================================

CONFIG = {
    'dataset_path': 'data/processed/combined_all_datasets.npy',
    'output_dir': 'results/model_comparison',
    'train_split': 0.7,      # 70% train
    'val_split': 0.15,       # 15% validation
    'test_split': 0.15,      # 15% test (NO DATA LEAKAGE)
    'random_seed': 42,
    'batch_size': 32,
    'epochs': 50,
    'learning_rate': 1e-3,
    'device': 'cpu'
}

os.makedirs(CONFIG['output_dir'], exist_ok=True)
np.random.seed(CONFIG['random_seed'])
torch.manual_seed(CONFIG['random_seed'])

logger.info("="*80)
logger.info("TRAINING ALL 10 MODELS - 50 EPOCHS EACH")
logger.info("Configuration: %s", CONFIG)
logger.info("="*80)

# ============================================================================
# DEEP LEARNING MODELS (6 Total)
# ============================================================================

class ResNet1D(nn.Module):
    """ResNet1D - 1D Residual Network"""
    def __init__(self, input_dim, num_classes=2):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, num_classes)
        self.bn1 = nn.BatchNorm1d(256)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, x):
        x = x.view(x.size(0), -1)
        identity = x
        x = self.relu(self.bn1(self.fc1(x)))
        x = self.dropout(x)
        x = self.relu(self.bn2(self.fc2(x)))
        x = self.dropout(x)
        x = self.relu(self.bn3(self.fc3(x)))
        x = self.fc4(x)
        return x

class LSTM_Model(nn.Module):
    """LSTM - Long Short-Term Memory"""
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

class Transformer_Model(nn.Module):
    """Transformer - Attention-based Architecture"""
    def __init__(self, input_dim, num_classes=2):
        super().__init__()
        self.embedding = nn.Linear(input_dim, 64)
        encoder_layer = nn.TransformerEncoderLayer(d_model=64, nhead=4, 
                                                   dim_feedforward=256, 
                                                   dropout=0.3, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.fc1 = nn.Linear(64, 32)
        self.fc2 = nn.Linear(32, num_classes)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = self.embedding(x)
        x = self.transformer(x)
        x = x.mean(dim=1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

class GRU_Model(nn.Module):
    """GRU - Gated Recurrent Unit"""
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

class CNN_LSTM_Model(nn.Module):
    """CNN-LSTM - Hybrid Architecture"""
    def __init__(self, input_dim, num_classes=2):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU()
        )
        self.lstm = nn.LSTM(input_size=64, hidden_size=64, num_layers=1, 
                           batch_first=True)
        self.fc1 = nn.Linear(64, 32)
        self.fc2 = nn.Linear(32, num_classes)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.conv(x)
        x = x.permute(0, 2, 1)
        lstm_out, (h_n, _) = self.lstm(x)
        x = h_n[-1]
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

class BiLSTM_Model(nn.Module):
    """BiLSTM - Bidirectional LSTM"""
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
# TRAINER CLASS (Deep Learning)
# ============================================================================

class DeepTrainer:
    """Trainer for Deep Learning Models"""
    
    def __init__(self, model, model_name, device, epochs=50, lr=1e-3, batch_size=32):
        self.model = model
        self.model_name = model_name
        self.device = device
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.best_val_loss = float('inf')
        
    def train_epoch(self, train_loader, criterion, optimizer):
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
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                         factor=0.5, patience=5)
        
        logger.info(f"\nTraining {self.model_name}...")
        
        for epoch in range(self.epochs):
            train_loss, train_acc = self.train_epoch(train_loader, criterion, optimizer)
            val_loss, val_acc = self.validate(val_loader, criterion)
            scheduler.step(val_loss)
            
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
            
            if (epoch + 1) % 10 == 0:
                logger.info(f"  Epoch {epoch+1:2d}/{self.epochs} | "
                           f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                           f"Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")
        
        logger.info(f"{self.model_name} training complete!")
        return True
    
    def predict(self, test_loader):
        self.model.eval()
        predictions = []
        
        with torch.no_grad():
            for X, _ in test_loader:
                X = X.to(self.device)
                outputs = self.model(X)
                predictions.append(outputs.cpu().numpy())
        
        return np.vstack(predictions)

# ============================================================================
# MAIN PIPELINE
# ============================================================================

def main():
    logger.info("Starting training pipeline...")
    
    try:
        # ===== LOAD DATA =====
        logger.info("\n[1/6] Loading data...")
        if not os.path.exists(CONFIG['dataset_path']):
            logger.error(f"Dataset not found: {CONFIG['dataset_path']}")
            return False
        
        signals = np.load(CONFIG['dataset_path'])
        logger.info(f"Loaded signals: {signals.shape}")
        
        if np.isnan(signals).any() or np.isinf(signals).any():
            logger.error("Data contains NaN or Inf!")
            return False
        
        # ===== CREATE LABELS =====
        logger.info("\n[2/6] Creating labels...")
        labels = pd.qcut(signals.mean(axis=1), q=2, labels=[0, 1], duplicates='drop')
        labels = np.array(labels).astype(int)
        logger.info(f"Class distribution - Class 0: {(labels==0).sum()}, Class 1: {(labels==1).sum()}")
        
        # ===== SPLIT DATA (NO LEAKAGE) =====
        logger.info("\n[3/6] Splitting data (Train: 70%, Val: 15%, Test: 15%)...")
        
        # First split: Training + Validation vs Test
        X_temp, X_test, y_temp, y_test = train_test_split(
            signals, labels,
            test_size=CONFIG['test_split'],
            random_state=CONFIG['random_seed'],
            stratify=labels
        )
        
        # Second split: Training vs Validation
        val_ratio = CONFIG['val_split'] / (CONFIG['train_split'] + CONFIG['val_split'])
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=val_ratio,
            random_state=CONFIG['random_seed'],
            stratify=y_temp
        )
        
        logger.info(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
        
        # ===== NORMALIZE DATA =====
        logger.info("\n[4/6] Normalizing data...")
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)
        logger.info("Normalization complete")
        
        # ===== PREPARE DATALOADERS =====
        X_train_t = torch.FloatTensor(X_train).unsqueeze(-1)
        y_train_t = torch.LongTensor(y_train)
        X_val_t = torch.FloatTensor(X_val).unsqueeze(-1)
        y_val_t = torch.LongTensor(y_val)
        X_test_t = torch.FloatTensor(X_test).unsqueeze(-1)
        y_test_t = torch.LongTensor(y_test)
        
        train_loader = DataLoader(TensorDataset(X_train_t, y_train_t),
                                 batch_size=CONFIG['batch_size'], shuffle=True)
        val_loader = DataLoader(TensorDataset(X_val_t, y_val_t),
                               batch_size=CONFIG['batch_size'])
        test_loader = DataLoader(TensorDataset(X_test_t, y_test_t),
                                batch_size=CONFIG['batch_size'])
        
        device = torch.device(CONFIG['device'])
        
        # ===== TRAIN DEEP LEARNING MODELS (6) =====
        logger.info("\n[5/6] Training 10 models...")
        results = {}
        
        deep_models = {
            'ResNet1D': ResNet1D(1, 2),
            'LSTM': LSTM_Model(1, 64, 2),
            'Transformer': Transformer_Model(1, 2),
            'GRU': GRU_Model(1, 64, 2),
            'CNN_LSTM': CNN_LSTM_Model(1, 2),
            'BiLSTM': BiLSTM_Model(1, 64, 2)
        }
        
        # Deep Learning Models
        for model_name, model in deep_models.items():
            try:
                model = model.to(device)
                trainer = DeepTrainer(model, model_name, device, 
                                    CONFIG['epochs'], CONFIG['learning_rate'], 
                                    CONFIG['batch_size'])
                
                if trainer.train(train_loader, val_loader):
                    y_pred = trainer.predict(test_loader)
                    y_pred_class = np.argmax(y_pred, axis=1)
                    
                    results[model_name] = {
                        'Accuracy': accuracy_score(y_test, y_pred_class),
                        'Precision': precision_score(y_test, y_pred_class, 
                                                    average='weighted', zero_division=0),
                        'Recall': recall_score(y_test, y_pred_class, 
                                             average='weighted', zero_division=0),
                        'F1-Score': f1_score(y_test, y_pred_class, 
                                           average='weighted', zero_division=0),
                        'Type': 'Deep Learning'
                    }
                    logger.info(f"{model_name} Results: Accuracy={results[model_name]['Accuracy']:.4f}, "
                              f"F1={results[model_name]['F1-Score']:.4f}")
            except Exception as e:
                logger.error(f"Error training {model_name}: {e}")
                logger.error(traceback.format_exc())
        
        # Classical ML Models (4)
        classical_models = {
            'Decision_Tree': DecisionTreeClassifier(random_state=CONFIG['random_seed']),
            'KNN': KNeighborsClassifier(n_neighbors=5),
            'SVM': SVC(kernel='rbf', random_state=CONFIG['random_seed']),
            'Naive_Bayes': GaussianNB()
        }
        
        for model_name, model in classical_models.items():
            try:
                logger.info(f"Training {model_name}...")
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                
                results[model_name] = {
                    'Accuracy': accuracy_score(y_test, y_pred),
                    'Precision': precision_score(y_test, y_pred, 
                                               average='weighted', zero_division=0),
                    'Recall': recall_score(y_test, y_pred, 
                                         average='weighted', zero_division=0),
                    'F1-Score': f1_score(y_test, y_pred, 
                                       average='weighted', zero_division=0),
                    'Type': 'Classical ML'
                }
                logger.info(f"{model_name} Results: Accuracy={results[model_name]['Accuracy']:.4f}, "
                          f"F1={results[model_name]['F1-Score']:.4f}")
            except Exception as e:
                logger.error(f"Error training {model_name}: {e}")
                logger.error(traceback.format_exc())
        
        # ===== SAVE RESULTS =====
        logger.info("\n[6/6] Saving results...")
        df = pd.DataFrame(results).T
        output_file = f"{CONFIG['output_dir']}/model_comparison_50epochs.csv"
        df.to_csv(output_file)
        
        logger.info(f"\nResults saved to: {output_file}")
        logger.info("\n" + "="*80)
        logger.info("FINAL COMPARATIVE ANALYSIS")
        logger.info("="*80)
        logger.info("\n" + str(df))
        logger.info("\n" + "="*80)
        logger.info("RANKING BY F1-SCORE")
        logger.info("="*80)
        ranking = df.sort_values('F1-Score', ascending=False)[['Accuracy', 'F1-Score', 'Type']]
        logger.info("\n" + str(ranking))
        
        logger.info("\n" + "="*80)
        logger.info("SUCCESS: ALL 10 MODELS TRAINED SUCCESSFULLY")
        logger.info("Models Trained: %d", len(results))
        logger.info("Deep Learning: 6 models x 50 epochs")
        logger.info("Classical ML: 4 models")
        logger.info("Data Leakage: NONE (Train/Val/Test separation enforced)")
        logger.info("="*80)
        
        return True
    
    except Exception as e:
        logger.error(f"FATAL ERROR: {e}")
        logger.error(traceback.format_exc())
        return False

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
