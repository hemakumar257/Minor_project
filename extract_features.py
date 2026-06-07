import os
import torch
import torch.nn as nn
import numpy as np
import logging

# Setup Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# CONFIG
ENCODER_PATH = 'models/ssl_encoder_best.pt'
DATASET_PATH = 'data/processed/combined_all_datasets.npy'
OUTPUT_PATH = 'data/processed/embeddings.npy'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class SimpleEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=32, stride=2, padding=15),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=32, stride=2, padding=15),
            nn.BatchNorm1d(64),
            nn.ReLU()
        )
        self.fc_enc = nn.Linear(64, 64)
    
    def forward(self, x):
        x = self.encoder(x)
        # Global average pooling
        x = torch.mean(x, dim=2)
        x = self.fc_enc(x)
        return x

def extract():
    logger.info(f"Loading data from {DATASET_PATH}...")
    signals = np.load(DATASET_PATH)
    logger.info(f"Data shape: {signals.shape}")
    
    logger.info(f"Loading encoder from {ENCODER_PATH}...")
    model = SimpleEncoder()
    checkpoint = torch.load(ENCODER_PATH, map_location=DEVICE)
    
    msd = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
    
    # Filter state dict as needed
    filtered_sd = {}
    for k, v in msd.items():
        if k.startswith('encoder.'):
            filtered_sd[k] = v
        elif k.startswith('fc_enc.'):
            filtered_sd[k] = v
            
    try:
        model.load_state_dict(filtered_sd)
    except Exception as e:
        logger.error(f"Failed to load state dict: {e}")
        return

    model.to(DEVICE)
    model.eval()
    
    logger.info("Extracting embeddings...")
    embeddings = []
    batch_size = 128
    
    with torch.no_grad():
        for i in range(0, len(signals), batch_size):
            batch = signals[i:i+batch_size]
            batch_tensor = torch.FloatTensor(batch).unsqueeze(1).to(DEVICE)
            
            z = model(batch_tensor)
            embeddings.append(z.cpu().numpy())
            
            if (i + batch_size) % 5000 < batch_size:
                logger.info(f"  Processed {min(i + batch_size, len(signals))} / {len(signals)}")
                
    embeddings = np.vstack(embeddings)
    logger.info(f"Total embeddings shape: {embeddings.shape}")
    
    np.save(OUTPUT_PATH, embeddings)
    logger.info(f"Saved to {OUTPUT_PATH}")

if __name__ == "__main__":
    extract()
