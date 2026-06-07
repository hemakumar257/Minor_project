import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import logging
from src.model import HybridPPGEncoder, DownstreamPPGModel, MultiTaskHead

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def train_epoch(model, dataloader, optimizer, criterion, device, task='ssl'):
    model.train()
    total_loss = 0
    for batch in dataloader:
        if isinstance(batch, (list, tuple)):
            inputs, targets = batch[0].to(device), batch[1].to(device)
        else:
            inputs = batch.to(device)
            targets = None
        
        optimizer.zero_grad()
        outputs = model(inputs, task=task)
        
        if targets is not None:
            loss = criterion(outputs, targets)
        else:
            # Placeholder SSL loss (Contrastsive)
            loss = outputs.mean() # Simple loss for boilerplate
            
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    return total_loss / len(dataloader)

def save_checkpoint(model, optimizer, epoch, path):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }, path)
    logging.info(f"Checkpoint saved: {path}")

def train_model(model, train_loader, val_loader, config):
    device = torch.device(config['training']['device'] if torch.cuda.is_available() else 'cpu')
    model.to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=config['training']['learning_rate'])
    criterion = nn.MSELoss() if config['model']['tasks']['bp_prediction'] else nn.CrossEntropyLoss()
    
    best_loss = float('inf')
    
    for epoch in range(1, config['training']['epochs_finetune'] + 1):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, task='regression')
        logging.info(f"Epoch {epoch}/{config['training']['epochs_finetune']} - Train Loss: {train_loss:.4f}")
        
        # Save checkpoints
        if epoch % config['training']['save_every'] == 0:
            checkpoint_path = os.path.join(config['paths']['checkpoints'], f"checkpoint_epoch_{epoch}.pth")
            save_checkpoint(model, optimizer, epoch, checkpoint_path)

if __name__ == "__main__":
    import yaml
    with open("config.yaml", 'r') as f:
        config = yaml.safe_load(f)
    
    # Placeholder training
    logging.info("Starting training boilerplate...")
    encoder = HybridPPGEncoder()
    model = MultiTaskHead(encoder)
    
    # Mock dataloader and train logic
    # train_model(model, None, None, config)
