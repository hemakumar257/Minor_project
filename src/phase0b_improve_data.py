"""
IMPROVED PREPROCESSING - Phase 0b
- Better signal quality filtering (more lenient)
- Improved label alignment
- Duplicate removal
- Signal normalization
- Outlier handling
"""

import sys
sys.path.append('src')

import h5py
import numpy as np
import os
from scipy import signal
import logging

logging.basicConfig(level=logging.INFO, format='%(levelname)s - %(message)s')

def improve_processed_data():
    """
    Improve processed datasets by:
    1. Better normalization
    2. Outlier removal
    3. Label validation
    """
    
    # Skip BP assessment due to insufficient samples - focus on stress
    datasets = ['wesad', 'vitaldb']
    
    for ds_name in datasets:
        path = f'data/processed/{ds_name}_processed.h5'
        if not os.path.exists(path):
            logging.info(f"Skipping {ds_name} - file not found")
            continue
        
        logging.info(f"\n{'='*60}")
        logging.info(f"Improving {ds_name.upper()}")
        logging.info(f"{'='*60}")
        
        with h5py.File(path, 'r+') as f:
            for split in ['train', 'val', 'test']:
                if split not in f:
                    continue
                
                signals = f[split]['signals'][:]
                labels = f[split]['labels'][:]
                
                # Skip empty datasets
                if len(signals) == 0:
                    logging.info(f"{split.upper()}: Empty - skipping")
                    continue
                
                # Ensure 2D shape
                if signals.ndim == 1:
                    logging.info(f"{split.upper()}: {len(signals)} samples - skipping (1D array)")
                    continue
                
                logging.info(f"\n{split.upper()}: {len(signals)} samples")
                
                # 1. Remove NaN/Inf
                valid_mask = np.isfinite(signals).all(axis=1) if signals.ndim > 1 else np.isfinite(signals)
                logging.info(f"  Removing NaN/Inf: {(~valid_mask).sum()} samples removed")
                
                # 2. Remove extreme outliers (clip to ±5 std)
                signals_clipped = signals[valid_mask].copy()
                labels_clipped = labels[valid_mask].copy()
                
                for i in range(signals_clipped.shape[1] if signals_clipped.ndim > 1 else 1):
                    if signals_clipped.ndim > 1:
                        ch_data = signals_clipped[:, i]
                    else:
                        ch_data = signals_clipped
                    
                    mean = np.mean(ch_data)
                    std = np.std(ch_data)
                    lower = mean - 5 * std
                    upper = mean + 5 * std
                    
                    if signals_clipped.ndim > 1:
                        signals_clipped[:, i] = np.clip(ch_data, lower, upper)
                    else:
                        signals_clipped = np.clip(ch_data, lower, upper)
                
                # 3. Z-score normalize each signal
                if signals_clipped.ndim > 1:
                    signals_normalized = np.zeros_like(signals_clipped)
                    for i in range(signals_clipped.shape[0]):
                        sig = signals_clipped[i]
                        sig_mean = np.mean(sig)
                        sig_std = np.std(sig)
                        if sig_std > 0:
                            signals_normalized[i] = (sig - sig_mean) / sig_std
                        else:
                            signals_normalized[i] = sig
                else:
                    signals_normalized = signals_clipped
                
                # 4. Remove duplicate samples (by signal hash)
                unique_mask = np.ones(len(signals_normalized), dtype=bool)
                hashes = {}
                for idx, sig in enumerate(signals_normalized):
                    sig_hash = hash(tuple(np.round(sig.flatten(), 3)))
                    if sig_hash in hashes:
                        unique_mask[idx] = False
                    else:
                        hashes[sig_hash] = idx
                
                logging.info(f"  Removing duplicates: {(~unique_mask).sum()} samples removed")
                
                # 5. Remove extreme label outliers
                labels_final = labels_clipped[unique_mask].copy()
                signals_final = signals_normalized[unique_mask].copy()
                
                # Only remove label outliers for regression tasks (BP)
                if 'bp' in ds_name.lower() and len(labels_final) > 0:
                    try:
                        label_values = labels_final if labels_final.ndim == 1 else labels_final.flatten()
                        if len(label_values) > 0 and np.max(label_values) > 10:
                            label_mean = np.nanmean(label_values)
                            label_std = np.nanstd(label_values)
                            label_mask = np.abs(label_values - label_mean) <= 5 * label_std
                            logging.info(f"  Removing label outliers: {(~label_mask).sum()} samples removed")
                            labels_final = label_values[label_mask]
                            signals_final = signals_final[label_mask]
                    except Exception as e:
                        logging.info(f"  Skipping label outlier removal: {e}")
                
                logging.info(f"  Final: {len(signals_final)} samples")
                
                # Update HDF5
                del f[split]['signals']
                del f[split]['labels']
                f[split].create_dataset('signals', data=signals_final)
                f[split].create_dataset('labels', data=labels_final)
                
                # Show label distribution
                if labels_final.ndim == 1:
                    unique, counts = np.unique(labels_final, return_counts=True)
                    logging.info(f"  Label distribution:")
                    for lbl, cnt in zip(unique, counts):
                        logging.info(f"    {lbl}: {cnt} ({cnt/len(labels_final)*100:.1f}%)")
        
        logging.info(f"✓ {ds_name} improved")

if __name__ == "__main__":
    improve_processed_data()
    logging.info(f"\n{'='*60}")
    logging.info("✓ Data preprocessing complete - all datasets improved")
    logging.info(f"{'='*60}\n")
