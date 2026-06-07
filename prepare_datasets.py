#!/usr/bin/env python3
"""
DATASET PREPARATION & RECTIFICATION SCRIPT
Generates missing datasets and prepares everything for SSL training
"""

import os
import numpy as np
import json
from scipy import signal as scipy_signal
import logging

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger()

def generate_synthetic_ppg_data(n_signals=500, signal_length=30000):
    """Generate synthetic PPG signals with realistic morphology"""
    print("\n" + "="*70)
    print("GENERATING SYNTHETIC PPG DATA")
    print("="*70)
    
    np.random.seed(42)
    synthetic_signals = []
    
    print(f"Generating {n_signals} synthetic PPG signals...")
    
    for i in range(n_signals):
        # Heart rate: 60-100 bpm randomly
        hr = np.random.uniform(60, 100)
        
        # Cardiac signal (main component)
        fs = 100  # Original sampling rate
        t = np.arange(signal_length) / fs
        cardiac_freq = hr / 60
        
        # Multi-component signal mimicking PPG
        dcComponent = 100
        acComponent = dcComponent * 0.02  # ~2% AC
        
        # Fundamental cardiac frequency
        cardiac = acComponent * np.sin(2 * np.pi * cardiac_freq * t)
        
        # Harmonic components (realistic PPG morphology)
        cardiac += acComponent * 0.5 * np.sin(2 * np.pi * cardiac_freq * 2 * t)
        cardiac += acComponent * 0.3 * np.sin(2 * np.pi * cardiac_freq * 3 * t)
        
        # Respiration (0.2-0.5 Hz) - amplitude modulation
        resp_freq = np.random.uniform(0.2, 0.5)
        respiratory = dcComponent * 0.01 * (1 + 0.5 * np.sin(2 * np.pi * resp_freq * t))
        
        # Combine components
        ppg = dcComponent + cardiac + respiratory
        
        # Add realistic noise
        noise = np.random.normal(0, dcComponent * 0.005, signal_length)
        ppg = ppg + noise
        
        # Ensure no NaN/Inf
        ppg = np.nan_to_num(ppg, nan=dcComponent, posinf=dcComponent, neginf=dcComponent)
        
        synthetic_signals.append(ppg)
        
        if (i + 1) % 100 == 0:
            print(f"  Generated {i+1}/{n_signals} signals")
    
    synthetic_signals = np.array(synthetic_signals)
    print(f"✓ Generated: {synthetic_signals.shape}")
    
    return synthetic_signals

def preprocess_signals(ppg_signals, original_fs=100, target_fs=64):
    """Preprocess: resample, filter, normalize, segment"""
    print("\n" + "="*70)
    print("PREPROCESSING SIGNALS")
    print("="*70)
    
    all_windows = []
    
    print(f"Preprocessing {len(ppg_signals)} signals...")
    print(f"  Original: {original_fs} Hz → Target: {target_fs} Hz")
    print(f"  Filter: 0.5-8.0 Hz (bandpass)")
    print(f"  Segmentation: 512-sample windows (50% overlap)")
    
    for idx, ppg in enumerate(ppg_signals):
        # Step 1: Resample
        n_samples_new = int(len(ppg) * target_fs / original_fs)
        ppg_resampled = scipy_signal.resample(ppg, n_samples_new)
        
        # Step 2: Bandpass filter (0.5-8 Hz)
        nyquist = target_fs / 2
        low = 0.5 / nyquist
        high = 8.0 / nyquist
        
        if low > 0 and high < 1:
            b, a = scipy_signal.butter(4, [low, high], btype='band')
            ppg_filtered = scipy_signal.filtfilt(b, a, ppg_resampled)
        else:
            ppg_filtered = ppg_resampled
        
        # Step 3: Normalize (z-score)
        ppg_mean = np.mean(ppg_filtered)
        ppg_std = np.std(ppg_filtered)
        
        if ppg_std > 0:
            ppg_normalized = (ppg_filtered - ppg_mean) / ppg_std
        else:
            ppg_normalized = ppg_filtered - ppg_mean
        
        # Clip extreme values
        ppg_normalized = np.clip(ppg_normalized, -5, 5)
        
        # Step 4: Segment into 512-sample windows with 50% overlap
        window_size = 512
        stride = window_size // 2
        
        for start in range(0, len(ppg_normalized) - window_size + 1, stride):
            window = ppg_normalized[start:start + window_size]
            if len(window) == window_size:
                all_windows.append(window)
        
        if (idx + 1) % 50 == 0:
            print(f"  Processed {idx+1}/{len(ppg_signals)} signals → {len(all_windows)} windows so far")
    
    all_windows = np.array(all_windows)
    print(f"✓ Generated {len(all_windows)} windows")
    print(f"  Shape: {all_windows.shape}")
    print(f"  Range: [{all_windows.min():.3f}, {all_windows.max():.3f}]")
    print(f"  Mean: {all_windows.mean():.6f}, Std: {all_windows.std():.6f}")
    
    return all_windows

def save_dataset(windows, dataset_name, output_dir="data/processed"):
    """Save preprocessed dataset"""
    print("\n" + "="*70)
    print(f"SAVING {dataset_name.upper()} DATASET")
    print("="*70)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Save windows
    filename = f"{output_dir}/{dataset_name}_ppg.npy"
    np.save(filename, windows)
    file_size = os.path.getsize(filename) / 1e6
    print(f"✓ Saved: {filename}")
    print(f"  Size: {file_size:.1f}MB")
    print(f"  Shape: {windows.shape}")
    
    # Save metadata
    meta = {
        'dataset': dataset_name,
        'total_windows': int(len(windows)),
        'window_size': 512,
        'sampling_rate': 64,
        'duration_per_window': 8.0,
        'total_duration_hours': (len(windows) * 512) / 64 / 3600,
        'preprocessing': {
            'original_fs': 100,
            'target_fs': 64,
            'filter': '0.5-8.0 Hz bandpass',
            'normalization': 'z-score with [-5,5] clipping'
        },
        'statistics': {
            'min': float(windows.min()),
            'max': float(windows.max()),
            'mean': float(windows.mean()),
            'std': float(windows.std()),
            'nan_count': int(np.isnan(windows).sum()),
            'inf_count': int(np.isinf(windows).sum())
        }
    }
    
    meta_filename = f"{output_dir}/{dataset_name}_metadata.json"
    with open(meta_filename, 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"✓ Saved: {meta_filename}")
    
    return filename, meta_filename

def main():
    print("\n")
    print("╔" + "="*68 + "╗")
    print("║" + "DATASET PREPARATION & RECTIFICATION".center(68) + "║")
    print("║" + "Preparing datasets for SSL training".center(68) + "║")
    print("╚" + "="*68 + "╝")
    
    # Step 1: Generate synthetic PPG data
    synthetic_signals = generate_synthetic_ppg_data(n_signals=500, signal_length=30000)
    
    # Step 2: Preprocess
    synthetic_windows = preprocess_signals(synthetic_signals)
    
    # Step 3: Save
    synthetic_file, _ = save_dataset(synthetic_windows, 'synthetic')
    
    print("\n" + "="*70)
    print("DATASET STATUS AFTER RECTIFICATION")
    print("="*70)
    
    # Load and verify all datasets
    datasets_status = {}
    
    # Check VitalDB
    if os.path.exists("data/processed/vitaldb_ppg.npy"):
        vitaldb = np.load("data/processed/vitaldb_ppg.npy")
        datasets_status['VitalDB'] = {
            'status': '✅ READY',
            'windows': len(vitaldb),
            'size_mb': os.path.getsize("data/processed/vitaldb_ppg.npy") / 1e6
        }
    
    # Check Synthetic
    if os.path.exists("data/processed/synthetic_ppg.npy"):
        synthetic = np.load("data/processed/synthetic_ppg.npy")
        datasets_status['Synthetic'] = {
            'status': '✅ READY',
            'windows': len(synthetic),
            'size_mb': os.path.getsize("data/processed/synthetic_ppg.npy") / 1e6
        }
    
    print("\nDatasets Summary:")
    print("-" * 70)
    total_windows = 0
    for name, info in datasets_status.items():
        print(f"{name:15} | {info['status']:12} | {info['windows']:6} windows | {info['size_mb']:6.1f}MB")
        total_windows += info['windows']
    
    print("-" * 70)
    print(f"{'TOTAL':15} | {'':12} | {total_windows:6} windows")
    
    print("\n" + "="*70)
    print("READY FOR SSL TRAINING")
    print("="*70)
    print(f"""
✅ Successfully prepared {len(datasets_status)} datasets
✅ Total windows: {total_windows} 
✅ Total duration: {(total_windows * 512) / 64 / 3600:.1f} hours
✅ All datasets preprocessed and normalized

NEXT STEP: Start SSL pre-training with:
    python src/phase3_ssl_train.py

Training will use:
    - Input dataset: Combined VitalDB + Synthetic ({total_windows} windows)
    - Window size: 512 samples
    - Sampling rate: 64 Hz
    - Preprocessing: ✓ Resampled ✓ Filtered ✓ Normalized

Ready to proceed! 🚀
""")

if __name__ == "__main__":
    main()
