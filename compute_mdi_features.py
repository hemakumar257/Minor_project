#!/usr/bin/env python3
"""
MDI FEATURE COMPUTATION
Multi-Dynamic Index computation on all trained representations
"""

import os
import numpy as np
import json
from scipy import signal, stats
import logging

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger()

os.makedirs('results', exist_ok=True)

def compute_mdi(signal_data, fs=64):
    """Compute Multi-Dynamic Index for a PPG signal"""
    try:
        # Squared signal
        s2 = signal_data ** 2
        
        # Relative power
        power = np.sum(s2) / len(s2)
        
        # Dynamic range
        dyn_range = np.max(s2) - np.min(s2)
        
        # Normalization
        if dyn_range > 0:
            mdi = power / (dyn_range + 1e-6)
        else:
            mdi = power
        
        # Clamp to 0-1 range
        mdi = np.clip(mdi, 0, 1)
        
        return mdi
    except:
        return np.nan

def compute_all_features(data_path):
    """Compute features for all windows"""
    print("\n" + "="*70)
    print("MDI FEATURE COMPUTATION")
    print("="*70)
    
    if not os.path.exists(data_path):
        print(f"Data not found: {data_path}")
        return {}
    
    # Load data
    print(f"\nLoading data: {data_path}")
    data = np.load(data_path)
    print(f"Shape: {data.shape}")
    
    # Compute MDI
    print("\nComputing MDI for all windows...")
    mdi_scores = []
    
    for i, window in enumerate(data):
        mdi = compute_mdi(window)
        mdi_scores.append(mdi)
        
        if (i + 1) % 5000 == 0:
            print(f"  Processed {i+1}/{len(data)} windows")
    
    mdi_scores = np.array(mdi_scores)
    
    print(f"\nMDI Statistics:")
    print(f"  Mean: {np.nanmean(mdi_scores):.4f}")
    print(f"  Std:  {np.nanstd(mdi_scores):.4f}")
    print(f"  Min:  {np.nanmin(mdi_scores):.4f}")
    print(f"  Max:  {np.nanmax(mdi_scores):.4f}")
    print(f"  NaN:  {np.isnan(mdi_scores).sum()}")
    
    # Save
    print("\nSaving MDI features...")
    np.save('results/mdi_scores.npy', mdi_scores)
    
    features = {
        'mdi_mean': float(np.nanmean(mdi_scores)),
        'mdi_std': float(np.nanstd(mdi_scores)),
        'mdi_min': float(np.nanmin(mdi_scores)),
        'mdi_max': float(np.nanmax(mdi_scores)),
        'windows_computed': int(len(mdi_scores)),
        'nan_count': int(np.isnan(mdi_scores).sum())
    }
    
    return features

def main():
    print("\n" + "="*80)
    print("MDI FEATURE EXTRACTION FOR ALL DATASETS".center(80))
    print("="*80)
    
    data_path = 'data/processed/combined_all_datasets.npy'
    
    features = compute_all_features(data_path)
    
    # Save feature summary
    with open('results/mdi_summary.json', 'w') as f:
        json.dump(features, f, indent=2)
    
    print("\n" + "="*70)
    print("MDI COMPUTATION COMPLETE")
    print("="*70)
    print(f"""
✅ MDI features computed for all {features['windows_computed']:,} windows
✓ Results saved to: results/mdi_scores.npy
✓ Summary saved to: results/mdi_summary.json

Feature Statistics:
  • Mean MDI: {features['mdi_mean']:.4f}
  • Std MDI:  {features['mdi_std']:.4f}
  • Range:    [{features['mdi_min']:.4f}, {features['mdi_max']:.4f}]
""")
    
    return 0

if __name__ == "__main__":
    import sys
    sys.exit(main())
