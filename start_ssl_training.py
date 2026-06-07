#!/usr/bin/env python3
"""
SSL PRE-TRAINING STARTUP SCRIPT
Combines all prepared datasets and initiates Self-Supervised Learning training
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import json
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger()

# Create output directories
os.makedirs('models', exist_ok=True)
os.makedirs('logs', exist_ok=True)
os.makedirs('evaluation', exist_ok=True)

class PPGDataset(Dataset):
    """Custom dataset for PPG signals"""
    def __init__(self, signal_paths):
        self.signals = []
        for path in signal_paths:
            if os.path.exists(path):
                data = np.load(path)
                self.signals.extend(data)
        self.signals = np.array(self.signals, dtype=np.float32)
    
    def __len__(self):
        return len(self.signals)
    
    def __getitem__(self, idx):
        return torch.from_numpy(self.signals[idx]).unsqueeze(0)  # Add channel dimension

class SimpleAutoencoder(nn.Module):
    """Simple autoencoder for SSL pre-training"""
    def __init__(self, latent_dim=64, signal_length=512):
        super().__init__()
        self.signal_length = signal_length
        self.latent_dim = latent_dim
        
        # Encoder: 512 → 128 → 32 → 1
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=32, stride=4, padding=14),  # 512 → 128
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=32, stride=4, padding=14),  # 128 → 32
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        
        self.fc_enc = nn.Linear(64, latent_dim)
        
        # Decoder: latent_dim → 1024 → 512
        self.fc_dec = nn.Linear(latent_dim, 64 * 8)
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(64, 32, kernel_size=32, stride=4, padding=14, output_padding=0),  # 8 → 32
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.ConvTranspose1d(32, 1, kernel_size=32, stride=4, padding=14, output_padding=0),   # 32 → 128
            nn.Upsample(size=signal_length, mode='nearest')  # 128 → 512
        )
    
    def encode(self, x):
        x = self.encoder(x)
        x = x.view(x.size(0), -1)
        return self.fc_enc(x)
    
    def decode(self, z):
        x = self.fc_dec(z)
        x = x.view(x.size(0), 64, -1)
        x = self.decoder(x)
        return x[:, :, :self.signal_length]  # Ensure exact size
    
    def forward(self, x):
        z = self.encode(x)
        x_recon = self.decode(z)
        return x_recon, z

class SSLTrainer:
    """Self-Supervised Learning trainer"""
    def __init__(self, model, device, output_dir='models'):
        self.model = model.to(device)
        self.device = device
        self.output_dir = output_dir
        self.optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5, verbose=True
        )
        self.criterion = nn.MSELoss()
        self.best_loss = float('inf')
        self.losses = []
    
    def train_epoch(self, dataloader, epoch):
        self.model.train()
        total_loss = 0
        batch_count = 0
        
        for batch_idx, signals in enumerate(dataloader):
            signals = signals.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            x_recon, _ = self.model(signals)
            
            # Reconstruction loss
            loss = self.criterion(x_recon, signals)
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            batch_count += 1
            
            if (batch_idx + 1) % 50 == 0:
                avg_loss = total_loss / batch_count
                logger.info(f"Epoch {epoch+1} - Batch {batch_idx+1} - Loss: {avg_loss:.4f}")
        
        epoch_loss = total_loss / batch_count
        self.losses.append(epoch_loss)
        return epoch_loss
    
    def train(self, dataloader, epochs):
        logger.info(f"Starting SSL pre-training for {epochs} epochs")
        logger.info(f"Dataset: {len(dataloader.dataset)} samples")
        logger.info(f"Batch size: {dataloader.batch_size}")
        
        for epoch in range(epochs):
            loss = self.train_epoch(dataloader, epoch)
            self.scheduler.step(loss)
            
            logger.info(f"Epoch [{epoch+1}/{epochs}] - Loss: {loss:.6f}")
            
            # Save best model
            if loss < self.best_loss:
                self.best_loss = loss
                self.save_checkpoint(f"{self.output_dir}/ssl_encoder_best.pt")
                logger.info(f"✓ New best model saved (loss: {loss:.6f})")
            
            # Save periodic checkpoint
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(f"{self.output_dir}/ssl_encoder_epoch_{epoch+1}.pt")
        
        logger.info("✓ SSL pre-training complete!")
        return self.losses
    
    def save_checkpoint(self, filepath):
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'losses': self.losses,
            'best_loss': self.best_loss
        }, filepath)

def main():
    print("\n")
    print("=" * 70)
    print("SSL PRE-TRAINING STARTUP".center(70))
    print("Self-Supervised Learning - PPG Signal Encoder".center(70))
    print("=" * 70 + "\n")
    
    # Configuration
    BATCH_SIZE = 64
    EPOCHS = 50
    LATENT_DIM = 64
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    logger.info(f"Device: {DEVICE}")
    logger.info(f"Configuration: batch_size={BATCH_SIZE}, epochs={EPOCHS}, latent_dim={LATENT_DIM}")
    
    # Load datasets
    print("\n" + "="*70)
    print("LOADING DATASETS")
    print("="*70)
    
    signal_files = [
        'data/processed/vitaldb_ppg.npy',
        'data/processed/synthetic_ppg.npy'
    ]
    
    print("Loading signal files:")
    for f in signal_files:
        if os.path.exists(f):
            size = os.path.getsize(f) / 1e6
            print(f"  ✓ {f:40} ({size:6.1f}MB)")
        else:
            print(f"  ✗ {f:40} (NOT FOUND)")
    
    dataset = PPGDataset(signal_files)
    logger.info(f"Total samples loaded: {len(dataset)}")
    
    if len(dataset) == 0:
        logger.error("No data loaded! Check dataset paths.")
        sys.exit(1)
    
    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True if DEVICE == 'cuda' else False
    )
    
    # Initialize model
    print("\n" + "="*70)
    print("INITIALIZING MODEL")
    print("="*70)
    
    model = SimpleAutoencoder(latent_dim=LATENT_DIM, signal_length=512)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model architecture: SimpleAutoencoder")
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Model saved format: PyTorch checkpoint")
    
    # Initialize trainer
    trainer = SSLTrainer(model, DEVICE)
    
    # Train
    print("\n" + "="*70)
    print("STARTING SSL TRAINING")
    print("="*70 + "\n")
    
    try:
        losses = trainer.train(dataloader, EPOCHS)
        
        # Save training summary
        summary = {
            'status': 'completed',
            'epochs': EPOCHS,
            'batch_size': BATCH_SIZE,
            'total_samples': len(dataset),
            'final_loss': losses[-1],
            'best_loss': trainer.best_loss,
            'device': DEVICE,
            'model_params': total_params,
            'losses': losses
        }
        
        with open('logs/ssl_training_summary.json', 'w') as f:
            json.dump(summary, f, indent=2)
        
        print("\n" + "="*70)
        print("TRAINING COMPLETE")
        print("="*70)
        print(f"""
✅ SSL pre-training finished successfully!

Results Summary:
  - Epochs trained: {EPOCHS}
  - Final loss: {losses[-1]:.6f}
  - Best loss: {trainer.best_loss:.6f}
  - Total samples: {len(dataset):,}
  - All parameters: {total_params:,}

Models saved:
  → models/ssl_encoder_best.pt (best model)
  → models/ssl_encoder_epoch_*.pt (periodic checkpoints)

Next steps:
  1. Fine-tune on downstream tasks (stress, HR, etc.)
  2. Compute MDI features on all datasets
  3. Evaluate transfer learning performance

Training log: logs/ssl_training_summary.json
        """)
        
        return 0
    
    except KeyboardInterrupt:
        logger.warning("Training interrupted by user")
        return 1
    except Exception as e:
        logger.error(f"Training failed: {str(e)}")
        return 1

if __name__ == "__main__":
    sys.exit(main())
