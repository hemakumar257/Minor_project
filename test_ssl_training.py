import os
import sys
import logging

# Add src to path
sys.path.append(os.path.abspath("src"))

from ssl_train import train_ssl

def verify_ssl():
    config = {
        'batch_size': 16, # Low for quick test
        'lr': 1e-4,
        'epochs': 1
    }
    
    logging.info(f"--- Verifying SSL Pre-training (1 Epoch) ---")
    
    if os.path.exists("data/processed"):
        try:
            train_ssl(config)
            logging.info("SUCCESS: SSL pipeline verified.")
        except Exception as e:
            logging.error(f"FAILED: SSL verification error: {e}")
    else:
        logging.error("FAILED: No processed data found. Run Phase 3 verification first.")

if __name__ == "__main__":
    verify_ssl()
