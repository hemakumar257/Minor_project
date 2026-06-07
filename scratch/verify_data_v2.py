import numpy as np
import pandas as pd
import os

def verify_data():
    embeddings_path = 'data/processed/embeddings.npy'
    mdi_scores_csv_path = 'results/mdi_scores.csv'
    mdi_scores_npy_path = 'results/mdi_scores.npy'
    
    print(f"Loading embeddings from {embeddings_path}...")
    embeddings = np.load(embeddings_path)
    
    print(f"Loading MDI scores from {mdi_scores_csv_path}...")
    mdi_df = pd.read_csv(mdi_scores_csv_path)
    
    # Check if there is a 'mdi_score' column or similar
    print(f"MDI DataFrame columns: {mdi_df.columns.tolist()}")
    
    # Usually the score column is named 'mdi_score' or similar
    if 'mdi_score' in mdi_df.columns:
        mdi_scores = mdi_df['mdi_score'].values
    else:
        # Fallback to the first numeric column that isn't ID or similar
        numeric_cols = mdi_df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            mdi_scores = mdi_df[numeric_cols[0]].values
        else:
            raise ValueError("No numeric column found in MDI scores CSV")

    print(f"Embeddings shape: {embeddings.shape}")
    print(f"MDI scores shape: {mdi_scores.shape}")
    
    if len(embeddings) != len(mdi_scores):
        print(f"WARNING: Sample mismatch! {len(embeddings)} vs {len(mdi_scores)}")
    else:
        print("SUCCESS: Sample counts match.")
        
    # Check for NaN/Inf
    if np.isnan(embeddings).any() or np.isinf(embeddings).any():
        print("CRITICAL: Embeddings contain NaN or Inf values!")
    else:
        print("SUCCESS: Embeddings are clean.")
        
    if np.isnan(mdi_scores).any() or np.isinf(mdi_scores).any():
        print("CRITICAL: MDI scores contain NaN or Inf values!")
    else:
        print("SUCCESS: MDI scores are clean.")
        
    # Create binary labels
    median_mdi = np.median(mdi_scores)
    labels_clf = (mdi_scores > median_mdi).astype(int)
    print(f"Median MDI threshold: {median_mdi}")
    print(f"High MDI count: {np.sum(labels_clf)}")
    print(f"Low MDI count: {len(labels_clf) - np.sum(labels_clf)}")

if __name__ == "__main__":
    verify_data()
