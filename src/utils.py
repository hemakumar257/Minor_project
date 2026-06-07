import logging
import os
import yaml
import torch

def setup_logging(log_dir="logs", filename="experiment.log"):
    """
    Sets up logging to both console and file.
    """
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
        
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(log_dir, filename)),
            logging.StreamHandler()
        ]
    )
    logging.info("Logging initialized.")

def load_config(config_path="config.yaml"):
    """
    Loads YAML configuration.
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def get_device():
    """
    Determines the best available device (CUDA, MPS, or CPU).
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

def count_parameters(model):
    """
    Counts the number of trainable parameters in a model.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__ == "__main__":
    # Test logging
    setup_logging()
    logging.info("Test log message.")
    
    # Test device
    device = get_device()
    print(f"Using device: {device}")
