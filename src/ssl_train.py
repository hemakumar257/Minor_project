import os
import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import GradScaler, autocast
import logging
import matplotlib.pyplot as plt
from tqdm import tqdm

from model import HybridPPGEncoder, SimCLRModel
from augmentations import SimCLRAugmentor
from loss import NTXentLoss
from utils import setup_logging, get_device

class SSLDataset(Dataset):
    """
    Loads all processed HDF5 windows and applies SimCLR augmentations.
    """
    def __init__(self, processed_dir="data/processed", augmentor=None, max_samples=None):
        self.augmentor = augmentor
        self.signals = []
        
        # Load all .h5 files in processed_dir
        if not os.path.exists(processed_dir):
            logging.error(f"Processed directory {processed_dir} does not exist!")
            return

        for f in os.listdir(processed_dir):
            if f.endswith('.h5'):
                path = os.path.join(processed_dir, f)
                logging.info(f"Opening HDF5: {path}")
                try:
                    with h5py.File(path, 'r') as hf:
                        # We only take the 'train' split for SSL generally, or all
                        for split in ['train', 'val']:
                            if split in hf:
                                data = hf[split]['signals'][:]
                                if len(data) > 0:
                                    self.signals.append(data)
                                    logging.info(f" - Loaded {len(data)} signals from {f} ({split})")
                except Exception as e:
                    logging.error(f"Error reading {f}: {e}")
                            
        if len(self.signals) > 0:
            self.signals = np.concatenate(self.signals, axis=0)
            if max_samples is not None:
                self.signals = self.signals[:max_samples]
            logging.info(f"SSL Dataset initialized with {len(self.signals)} windows.")
        else:
            logging.error("No signals were loaded into SSLDataset!")

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        x = self.signals[idx]
        if x.ndim == 1:
            x = x[np.newaxis, :]
        x = torch.from_numpy(x).float()
        
        if self.augmentor:
            xi, xj = self.augmentor(x)
            return xi, xj
        return x

def train_ssl(config, max_samples=1000):
    setup_logging()
    device = get_device()
    logging.info(f"Using device: {device}")
    
    # 1. Dataset & Loader
    augmentor = SimCLRAugmentor(p=0.6)
    dataset = SSLDataset(augmentor=augmentor, max_samples=max_samples)
    loader = DataLoader(dataset, batch_size=config['batch_size'], shuffle=True, num_workers=4, pin_memory=True)
    
    # 2. Model & Loss
    encoder = HybridPPGEncoder()
    model = SimCLRModel(encoder).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['epochs'])
    criterion = NTXentLoss(temperature=0.5, device=device)
    
    # 3. Training Loop with AMP
    scaler = GradScaler()
    best_loss = float('inf')
    history = []
    
    for epoch in range(1, config['epochs'] + 1):
        model.train()
        total_loss = 0
        pbar = tqdm(loader, desc=f"Epoch {epoch}/{config['epochs']}")
        
        for xi, xj in pbar:
            xi, xj = xi.to(device), xj.to(device)
            
            with autocast():
                _, zi = model(xi)
                _, zj = model(xj)
                loss = criterion(zi, zj)
            
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
            
        avg_loss = total_loss / len(loader)
        history.append(avg_loss)
        logging.info(f"Epoch {epoch} Average Loss: {avg_loss:.4f}")
        
        scheduler.step()
        
        # Save best
        if avg_loss < best_loss:
            best_loss = avg_loss
            os.makedirs("models", exist_ok=True)
            torch.save(model.encoder.state_dict(), "models/pretrained_encoder.pt")
            logging.info(f"New best encoder saved at epoch {epoch}")
            
    # Plot results
    plt.plot(history)
    plt.title("SimCLR Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("NT-Xent Loss")
    plt.savefig("logs/ssl_loss_curve.png")
    plt.show()

if __name__ == "__main__":
    import numpy as np
    config = {
        'batch_size': 128,
        'lr': 1e-3,
        'epochs': 100
    }
    # verify directory exists before running
    if os.path.exists("data/processed"):
        try:
            train_ssl(config)
        except Exception as e:
            logging.error(f"SSL Training Error: {e}")
    else:
        logging.error("No processed data found in data/processed. Run Phase 3 first.")
