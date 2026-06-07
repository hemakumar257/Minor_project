#!/usr/bin/env python3
"""
ENHANCED SSL TRAINING - ALL 5 DATASETS COMBINED
Self-Supervised Learning with 47,122 training windows (104.7 hours)
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import json
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger()

os.makedirs('models', exist_ok=True)
os.makedirs('logs', exist_ok=True)

class PPGDataset(Dataset):
    def __init__(self, data_path):
        self.data = np.load(data_path)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return torch.from_numpy(self.data[idx]).float().unsqueeze(0)

class SimpleAutoencoder(nn.Module):
    def __init__(self, latent_dim=64, signal_length=512):
        super().__init__()
        self.signal_length = signal_length
        self.latent_dim = latent_dim
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=32, stride=4, padding=14),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=32, stride=4, padding=14),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        
        self.fc_enc = nn.Linear(64, latent_dim)
        
        # Decoder
        self.fc_dec = nn.Linear(latent_dim, 64 * 8)
        self.decoder = nn.Sequential(
            nn.ConvTranspose1d(64, 32, kernel_size=32, stride=4, padding=14, output_padding=0),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.ConvTranspose1d(32, 1, kernel_size=32, stride=4, padding=14, output_padding=0),
            nn.Upsample(size=signal_length, mode='nearest')
        )
    
    def encode(self, x):
        x = self.encoder(x)
        x = x.view(x.size(0), -1)
        return self.fc_enc(x)
    
    def decode(self, z):
        x = self.fc_dec(z)
        x = x.view(x.size(0), 64, -1)
        x = self.decoder(x)
        return x[:, :, :self.signal_length]
    
    def forward(self, x):
        z = self.encode(x)
        x_recon = self.decode(z)
        return x_recon, z

class SSLTrainer:
    def __init__(self, model, device, output_dir='models'):
        self.model = model.to(device)
        self.device = device
        self.output_dir = output_dir
        self.optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5, verbose=False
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
            
            self.optimizer.zero_grad()
            x_recon, _ = self.model(signals)
            
            loss = self.criterion(x_recon, signals)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            batch_count += 1
            
            if (batch_idx + 1) % 100 == 0:
                avg_loss = total_loss / batch_count
                logger.info(f"Epoch {epoch+1} - Batch {batch_idx+1} - Loss: {avg_loss:.6f}")
        
        epoch_loss = total_loss / batch_count
        self.losses.append(epoch_loss)
        return epoch_loss
    
    def train(self, dataloader, epochs):
        logger.info(f"Starting SSL pre-training (ALL DATASETS)")
        logger.info(f"Dataset: {len(dataloader.dataset):,} samples")
        logger.info(f"Batch size: {dataloader.batch_size}")
        logger.info(f"Epochs: {epochs}\n")
        
        for epoch in range(epochs):
            loss = self.train_epoch(dataloader, epoch)
            self.scheduler.step(loss)
            
            logger.info(f"Epoch [{epoch+1}/{epochs}] - Loss: {loss:.6f}")
            
            if loss < self.best_loss:
                self.best_loss = loss
                self.save_checkpoint(f"{self.output_dir}/ssl_encoder_best.pt")
            
            if (epoch + 1) % 10 == 0:
                self.save_checkpoint(f"{self.output_dir}/ssl_encoder_epoch_{epoch+1}.pt")
        
        logger.info(f"\n✓ SSL training complete!")
        return self.losses
    
    def save_checkpoint(self, filepath):
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'losses': self.losses,
            'best_loss': self.best_loss
        }, filepath)

def main():
    print("\n" + "="*80)
    print("SSL PRE-TRAINING WITH ALL 5 COMBINED DATASETS".center(80))
    print("="*80 + "\n")
    
    # Configuration
    BATCH_SIZE = 64
    EPOCHS = 50
    LATENT_DIM = 64
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    logger.info(f"Device: {DEVICE}")
    logger.info(f"Configuration: batch_size={BATCH_SIZE}, epochs={EPOCHS}, latent_dim={LATENT_DIM}\n")
    
    # Load combined dataset
    print("="*80)
    print("LOADING COMBINED DATASET")
    print("="*80)
    
    combined_file = 'data/processed/combined_all_datasets.npy'
    
    if not os.path.exists(combined_file):
        logger.error(f"Combined dataset not found: {combined_file}")
        logger.error("Run: python generate_all_datasets.py")
        return 1
    
    dataset = PPGDataset(combined_file)
    logger.info(f"Loaded: {combined_file}")
    logger.info(f"Total samples: {len(dataset):,}")
    logger.info(f"Total duration: {(len(dataset) * 512 / 64 / 3600):.1f} hours\n")
    
    dataloader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True if DEVICE == 'cuda' else False
    )
    
    # Initialize model
    print("="*80)
    print("INITIALIZING MODEL")
    print("="*80)
    
    model = SimpleAutoencoder(latent_dim=LATENT_DIM, signal_length=512)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Model: SimpleAutoencoder")
    logger.info(f"Parameters: {total_params:,}\n")
    
    # Train
    print("="*80)
    print("STARTING SSL TRAINING")
    print("="*80 + "\n")
    
    trainer = SSLTrainer(model, DEVICE)
    losses = trainer.train(dataloader, EPOCHS)
    
    # Save summary
    summary = {
        'status': 'completed',
        'epochs': EPOCHS,
        'batch_size': BATCH_SIZE,
        'total_samples': len(dataset),
        'total_duration_hours': (len(dataset) * 512 / 64 / 3600),
        'final_loss': float(losses[-1]),
        'best_loss': float(trainer.best_loss),
        'device': DEVICE,
        'model_params': total_params,
        'losses': [float(l) for l in losses]
    }
    
    with open('logs/ssl_training_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print("\n" + "="*80)
    print("TRAINING COMPLETE")
    print("="*80)
    print(f"""
✅ SSL pre-training finished!

Results:
  • Epochs trained: {EPOCHS}
  • Final loss: {losses[-1]:.6f}
  • Best loss: {trainer.best_loss:.6f}
  • Model saved: models/ssl_encoder_best.pt
  • Training log: logs/ssl_training_summary.json
  
Next: MDI feature computation (automatic)
""")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
