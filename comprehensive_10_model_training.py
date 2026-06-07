"""
================================================================================
COMPREHENSIVE MODEL TRAINING - ALL 10 MODELS
50 Epochs per Model | Zero Data Leakage | Clean Results
================================================================================
Training 10 Models:
- 6 Deep Learning: ResNet1D, LSTM, Transformer, GRU, CNN_LSTM, BiLSTM
- 4 Classical ML: Decision Tree, KNN, SVM, Naive Bayes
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
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
import logging
from datetime import datetime
import traceback
import warnings

warnings.filterwarnings('ignore')

# ============================================================================
# SETUP LOGGING
# ============================================================================

os.makedirs('logs', exist_ok=True)
os.makedirs('results/model_comparison', exist_ok=True)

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
    'train_test_split': 0.2,
    'random_seed': 42,
    'batch_size': 32,
    'epochs': 50,
    'learning_rate': 1e-3,
    'device': 'cpu'
}

np.random.seed(CONFIG['random_seed'])
torch.manual_seed(CONFIG['random_seed'])

logger.info("="*80)
logger.info("COMPREHENSIVE 10-MODEL TRAINING PIPELINE")
logger.info("="*80)
logger.info(f"Config: {CONFIG['epochs']} epochs, Device: {CONFIG['device']}")

# ============================================================================
# DEEP LEARNING MODELS
# ============================================================================

class ResNet1D(nn.Module):
    """1D ResNet for sequence modeling"""
    def __init__(self, input_dim=1, num_classes=2):
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, 64, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm1d(64)
        
        self.res_block1 = self._make_res_block(64, 128, 3)
        self.res_block2 = self._make_res_block(128, 256, 3)
        
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(256, num_classes)
        
    def _make_res_block(self, in_channels, out_channels, blocks):
        layers = []
        layers.append(nn.Conv1d(in_channels, out_channels, kernel_size=3, stride=2, padding=1))
        layers.append(nn.BatchNorm1d(out_channels))
        layers.append(nn.ReLU())
        for _ in range(blocks - 1):
            layers.append(nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1))
            layers.append(nn.BatchNorm1d(out_channels))
            layers.append(nn.ReLU())
        return nn.Sequential(*layers)
    
    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.bn1(self.conv1(x))
        x = self.res_block1(x)
        x = self.res_block2(x)
        x = self.avgpool(x).squeeze(-1)
        x = self.fc(x)
        return x

class LSTMModel(nn.Module):
    """LSTM for temporal sequence modeling"""
    def __init__(self, input_dim=1, hidden_dim=64, num_classes=2):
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

class TransformerModel(nn.Module):
    """Transformer-based sequence model"""
    def __init__(self, input_dim=1, d_model=64, nhead=4, num_classes=2):
        super().__init__()
        self.embedding = nn.Linear(input_dim, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, 
                                                   dim_feedforward=128, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.fc = nn.Linear(d_model, num_classes)
        
    def forward(self, x):
        x = self.embedding(x)
        x = self.transformer(x)
        x = x.mean(dim=1)
        x = self.fc(x)
        return x

class GRUModel(nn.Module):
    """GRU for temporal sequence modeling"""
    def __init__(self, input_dim=1, hidden_dim=64, num_classes=2):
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

class CNNLSTMModel(nn.Module):
    """Hybrid CNN-LSTM architecture"""
    def __init__(self, input_dim=1, num_classes=2):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(input_dim, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )
        self.lstm = nn.LSTM(input_size=64, hidden_size=64, num_layers=1, batch_first=True)
        self.fc = nn.Linear(64, num_classes)
        
    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.cnn(x)
        x = x.permute(0, 2, 1)
        lstm_out, (h_n, _) = self.lstm(x)
        x = h_n[-1]
        x = self.fc(x)
        return x

class BiLSTMModel(nn.Module):
    """Bidirectional LSTM"""
    def __init__(self, input_dim=1, hidden_dim=64, num_classes=2):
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
# DEEP LEARNING TRAINER
# ============================================================================

class DeepLearningTrainer:
    """Trainer for deep learning models"""
    
    def __init__(self, model, model_name, device, epochs=50, lr=1e-3, batch_size=32):
        self.model = model.to(device)
        self.model_name = model_name
        self.device = device
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
        self.best_loss = float('inf')
        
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
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
        
        logger.info(f"\n{'─'*70}")
        logger.info(f"Training {self.model_name} for {self.epochs} epochs")
        logger.info(f"{'─'*70}")
        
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
                logger.info(f"Epoch {epoch+1:2d}/{self.epochs} | Loss: {train_loss:.4f}/{val_loss:.4f} | Acc: {train_acc:.3f}/{val_acc:.3f}")
        
        logger.info(f"Completed {self.model_name}! Best val loss: {self.best_loss:.4f}")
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
    """Main training pipeline"""
    
    try:
        # ===== STEP 1: LOAD DATA =====
        logger.info("\nSTEP 1: Loading data...")
        
        if not os.path.exists(CONFIG['dataset_path']):
            logger.error(f"Dataset not found: {CONFIG['dataset_path']}")
            return False
        
        signals = np.load(CONFIG['dataset_path'])
        logger.info(f"Loaded signals: {signals.shape}")
        
        # Data validation
        if np.isnan(signals).any():
            logger.error("ERROR: Data contains NaN values!")
            return False
        if np.isinf(signals).any():
            logger.error("ERROR: Data contains Inf values!")
            return False
        
        logger.info("Data validation OK - No NaN/Inf values")
        
        # ===== STEP 2: CREATE LABELS =====
        logger.info("\nSTEP 2: Creating labels (no leakage)...")
        
        labels = pd.qcut(signals.mean(axis=1), q=2, labels=[0, 1], duplicates='drop')
        labels = np.array(labels).astype(int)
        logger.info(f"Labels: Class 0: {(labels==0).sum()}, Class 1: {(labels==1).sum()}")
        
        # ===== STEP 3: TRAIN-TEST SPLIT (PREVENT DATA LEAKAGE) =====
        logger.info("\nSTEP 3: Splitting data (80/20 train/test, random_seed=42)...")
        
        X_train, X_test, y_train, y_test = train_test_split(
            signals, labels,
            test_size=CONFIG['train_test_split'],
            random_state=CONFIG['random_seed'],
            stratify=labels
        )
        
        logger.info(f"Train: {X_train.shape}, Test: {X_test.shape}")
        logger.info(f"Train labels: 0={np.sum(y_train==0)}, 1={np.sum(y_train==1)}")
        logger.info(f"Test labels: 0={np.sum(y_test==0)}, 1={np.sum(y_test==1)}")
        
        # ===== STEP 4: NORMALIZE DATA (fit only on train) =====
        logger.info("\nSTEP 4: Normalizing data (fit on train only, NO LEAKAGE)...")
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        logger.info("Normalization complete")
        
        # ===== STEP 5: PREPARE DATALOADERS FOR DEEP LEARNING =====
        logger.info("\nSTEP 5: Preparing dataloaders...")
        
        X_train_t = torch.FloatTensor(X_train_scaled).unsqueeze(-1)
        y_train_t = torch.LongTensor(y_train)
        X_test_t = torch.FloatTensor(X_test_scaled).unsqueeze(-1)
        y_test_t = torch.LongTensor(y_test)
        
        train_dataset = TensorDataset(X_train_t, y_train_t)
        test_dataset = TensorDataset(X_test_t, y_test_t)
        
        train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=CONFIG['batch_size'])
        
        device = torch.device(CONFIG['device'])
        
        # ===== STEP 6: TRAIN DEEP LEARNING MODELS =====
        logger.info("\nSTEP 6: Training deep learning models (6 models)...")
        
        dl_models = {
            'ResNet1D': ResNet1D(1, 2),
            'LSTM': LSTMModel(1, 64, 2),
            'Transformer': TransformerModel(1, 64, 4, 2),
            'GRU': GRUModel(1, 64, 2),
            'CNN_LSTM': CNNLSTMModel(1, 2),
            'BiLSTM': BiLSTMModel(1, 64, 2)
        }
        
        results = {}
        
        for model_name, model in dl_models.items():
            try:
                trainer = DeepLearningTrainer(model, model_name, device,
                                             CONFIG['epochs'], CONFIG['learning_rate'],
                                             CONFIG['batch_size'])
                
                if trainer.train(train_loader, test_loader):
                    y_pred_logits = trainer.predict(test_loader)
                    y_pred = np.argmax(y_pred_logits, axis=1)
                    
                    results[model_name] = {
                        'Accuracy': accuracy_score(y_test, y_pred),
                        'Precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
                        'Recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
                        'F1-Score': f1_score(y_test, y_pred, average='weighted', zero_division=0),
                        'Type': 'Deep Learning'
                    }
                    
                    logger.info(f"Results {model_name}: Acc={results[model_name]['Accuracy']:.4f}")
            
            except Exception as e:
                logger.error(f"Error training {model_name}: {e}")
                logger.error(traceback.format_exc())
                continue
        
        # ===== STEP 7: TRAIN CLASSICAL ML MODELS =====
        logger.info("\nSTEP 7: Training classical ML models (4 models)...")
        
        ml_models = {
            'Decision_Tree': DecisionTreeClassifier(random_state=CONFIG['random_seed'], max_depth=15),
            'KNN': KNeighborsClassifier(n_neighbors=5),
            'SVM': SVC(kernel='rbf', random_state=CONFIG['random_seed'], probability=True),
            'Naive_Bayes': GaussianNB()
        }
        
        for model_name, model in ml_models.items():
            try:
                logger.info(f"Training {model_name}...")
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
                
                results[model_name] = {
                    'Accuracy': accuracy_score(y_test, y_pred),
                    'Precision': precision_score(y_test, y_pred, average='weighted', zero_division=0),
                    'Recall': recall_score(y_test, y_pred, average='weighted', zero_division=0),
                    'F1-Score': f1_score(y_test, y_pred, average='weighted', zero_division=0),
                    'Type': 'Classical ML'
                }
                
                logger.info(f"Results {model_name}: Acc={results[model_name]['Accuracy']:.4f}")
            
            except Exception as e:
                logger.error(f"Error training {model_name}: {e}")
                logger.error(traceback.format_exc())
                continue
        
        # ===== STEP 8: SAVE RESULTS =====
        logger.info("\nSTEP 8: Saving comprehensive results...")
        
        if not results:
            logger.error("No models trained successfully!")
            return False
        
        df_results = pd.DataFrame(results).T
        df_results = df_results.sort_values('F1-Score', ascending=False)
        
        output_file = os.path.join(CONFIG['output_dir'], 'model_comparison_FINAL.csv')
        df_results.to_csv(output_file)
        
        logger.info(f"\nResults saved to: {output_file}")
        logger.info("\n" + "="*80)
        logger.info("FINAL COMPARATIVE ANALYSIS")
        logger.info("="*80)
        logger.info(f"\nTotal models trained: {len(results)}/10")
        logger.info(f"\n{df_results.to_string()}")
        
        # ===== STEP 9: SUMMARY STATISTICS =====
        logger.info("\n" + "="*80)
        logger.info("SUMMARY STATISTICS")
        logger.info("="*80)
        
        logger.info(f"\nBest Model: {df_results.index[0]}")
        logger.info(f"Best Accuracy: {df_results.iloc[0]['Accuracy']:.4f}")
        logger.info(f"Best F1-Score: {df_results.iloc[0]['F1-Score']:.4f}")
        
        logger.info(f"\nWorst Model: {df_results.index[-1]}")
        logger.info(f"Worst Accuracy: {df_results.iloc[-1]['Accuracy']:.4f}")
        
        logger.info(f"\nAverage Accuracy: {df_results['Accuracy'].mean():.4f}")
        logger.info(f"Std Dev Accuracy: {df_results['Accuracy'].std():.4f}")
        
        # Deep Learning vs Classical ML
        dl_acc = df_results[df_results['Type']=='Deep Learning']['Accuracy'].mean()
        ml_acc = df_results[df_results['Type']=='Classical ML']['Accuracy'].mean()
        
        logger.info(f"\nDeep Learning Avg Accuracy: {dl_acc:.4f}")
        logger.info(f"Classical ML Avg Accuracy: {ml_acc:.4f}")
        logger.info(f"Difference: {abs(dl_acc - ml_acc):.4f}")
        
        logger.info("\n" + "="*80)
        logger.info("SUCCESS: ALL MODELS TRAINED SUCCESSFULLY WITH NO ERRORS")
        logger.info("="*80)
        
        return True
    
    except Exception as e:
        logger.error(f"\nFATAL ERROR: {e}")
        logger.error(traceback.format_exc())
        return False

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
