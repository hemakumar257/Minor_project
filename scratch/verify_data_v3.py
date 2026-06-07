import numpy as np
import pandas as pd
import os

def verify_data():
    embeddings_path = 'data/processed/embeddings.npy'
    mdi_csv_path = 'results/mdi_scores.csv'
    mdi_npy_path = 'results/mdi_scores.npy'
    signals_path = 'data/processed/combined_all_datasets.npy'
    
    print(f"Checking {embeddings_path}...")
    if os.path.exists(embeddings_path):
        emb = np.load(embeddings_path)
        print(f"Embeddings shape: {emb.shape}")
    else:
        print("Embeddings NOT found!")
        
    print(f"\nChecking {mdi_csv_path}...")
    if os.path.exists(mdi_csv_path):
        mdi_df = pd.read_csv(mdi_csv_path)
        print(f"MDI CSV shape: {mdi_df.shape}")
        print(f"MDI CSV columns: {mdi_df.columns.tolist()}")
        print(f"MDI CSV Sample:\n{mdi_df.head(2)}")
    else:
        print("MDI CSV NOT found!")
        
    print(f"\nChecking {mdi_npy_path}...")
    if os.path.exists(mdi_npy_path):
        mdi_npy = np.load(mdi_npy_path)
        print(f"MDI NPY shape: {mdi_npy.shape}")
    else:
        print("MDI NPY NOT found!")
        
    print(f"\nChecking {signals_path}...")
    if os.path.exists(signals_path):
        signals = np.load(signals_path)
        print(f"Signals shape: {signals.shape}")
    else:
        print("Signals NOT found!")

if __name__ == "__main__":
    verify_data()
