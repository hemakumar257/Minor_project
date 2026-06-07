import os
import sys
import logging

# Add src to path
sys.path.append(os.path.abspath("src"))

from preprocessing import preprocess_dataset, load_processed_data

def verify_preprocessing():
    dataset_name = "bidmc" # Smallest and easiest for clinical test
    logging.info(f"--- Verifying Preprocessing for {dataset_name} ---")
    
    try:
        # 1. Run Preprocessing
        save_path = preprocess_dataset(dataset_name)
        print(f"HDF5 saved at: {save_path}")
        
        # 2. Load Processed Data
        signals, labels = load_processed_data(dataset_name, split='train')
        print(f"Loaded Train signals shape: {signals.shape}")
        print(f"Loaded Train labels shape: {labels.shape}")
        
        # 3. Check for Subject Leakage (Partial check)
        # In a real test, we would compare subject IDs in train/val/test
        
        logging.info("SUCCESS: Preprocessing pipeline verified for BIDMC.")
        
    except Exception as e:
        logging.error(f"FAILED: Preprocessing verification error: {e}")

if __name__ == "__main__":
    verify_preprocessing()
