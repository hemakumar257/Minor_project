#!/usr/bin/env python3
"""
DATASET ANALYSIS & VERIFICATION SCRIPT
Analyzes first 3 datasets to identify and report issues
"""

import os
import numpy as np
import json
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(message)s')
logger = logging.getLogger()

def analyze_vitaldb():
    """Analyze VitalDB dataset"""
    print("\n" + "="*70)
    print("DATASET 1: VITALDB")
    print("="*70)
    
    vitaldb_file = "data/processed/vitaldb_ppg.npy"
    meta_file = "data/processed/vitaldb_metadata.json"
    
    issues = []
    
    if os.path.exists(vitaldb_file):
        print("✓ Dataset file exists")
        data = np.load(vitaldb_file)
        print(f"  Shape: {data.shape}")
        print(f"  Dtype: {data.dtype}")
        print(f"  Size: {data.nbytes/1e6:.1f}MB")
        print(f"  Range: [{data.min():.3f}, {data.max():.3f}]")
        print(f"  Mean: {data.mean():.3f}, Std: {data.std():.3f}")
        print(f"  NaN: {np.isnan(data).sum()}, Inf: {np.isinf(data).sum()}")
    else:
        issues.append("❌ vitaldb_ppg.npy NOT FOUND")
        print("❌ Dataset file missing")
    
    if os.path.exists(meta_file):
        print("✓ Metadata exists")
        with open(meta_file) as f:
            meta = json.load(f)
            print(f"  Records: {meta.get('total_records', 'N/A')}")
            print(f"  Windows: {meta.get('total_windows', 'N/A')}")
            print(f"  Sampling rate: {meta.get('sampling_rate', 'N/A')} Hz")
    else:
        issues.append("⚠️  Metadata file missing (non-critical)")
    
    if issues:
        print(f"\nISSUES FOUND: {len(issues)}")
        for issue in issues:
            print(f"  {issue}")
    else:
        print("\n✅ VITALDB: READY FOR TRAINING")
    
    return len(issues) == 0

def analyze_synthetic():
    """Analyze Synthetic dataset"""
    print("\n" + "="*70)
    print("DATASET 2: SYNTHETIC")
    print("="*70)
    
    raw_dir = "data/raw/"
    issues = []
    
    print("⚠️  NO PROCESSED SYNTHETIC DATASET FOUND")
    print("   Need to generate synthetic training data...")
    
    if os.path.exists(raw_dir):
        print(f"✓ Raw data directory exists")
        datasets = os.listdir(raw_dir)
        print(f"  Subdirs: {datasets}")
    else:
        issues.append("❌ Raw data directory missing")
    
    print("\nACTION REQUIRED:")
    print("  1. Generate or load synthetic PPG signals")
    print("  2. Preprocess: resample (64 Hz), filter (0.5-8 Hz), normalize")
    print("  3. Save to data/processed/synthetic_ppg.npy")
    print("  Expected output: (N, 512) array where N >= 1000")
    
    return False  # Needs to be created

def analyze_wesad():
    """Analyze WESAD dataset"""
    print("\n" + "="*70)
    print("DATASET 3: WESAD")
    print("="*70)
    
    raw_dir = "data/raw/Datasets/WESAD/"
    processed_file = "data/processed/wesad_ppg.npy"
    
    issues = []
    
    # Check raw data
    if os.path.exists(raw_dir):
        print("✓ WESAD raw directory exists")
        subjects = [d for d in os.listdir(raw_dir) if d.startswith('S')]
        print(f"  Subjects found: {len(subjects)} ({', '.join(subjects[:5])}...)")
    else:
        issues.append("❌ WESAD raw directory NOT FOUND")
        print("❌ WESAD raw directory missing")
    
    # Check processed data
    if os.path.exists(processed_file):
        print("✓ Processed file exists")
        data = np.load(processed_file)
        print(f"  Shape: {data.shape}")
        print(f"  Size: {data.nbytes/1e6:.1f}MB")
    else:
        issues.append("❌ wesad_ppg.npy NOT FOUND")
        print("❌ Processed data file missing")
    
    if issues:
        print(f"\nISSUES FOUND: {len(issues)}")
        for issue in issues:
            print(f"  {issue}")
        print("\nACTION REQUIRED:")
        print("  1. Verify WESAD data exists in data/raw/Datasets/WESAD/")
        print("  2. Extract PPG signals from each subject")
        print("  3. Apply preprocessing (resample, filter, normalize)")
        print("  4. Save to data/processed/wesad_ppg.npy")
        print("  Expected output: (N, 512) array where N >= 500")
    else:
        print("\n✅ WESAD: READY FOR TRAINING")
    
    return len(issues) == 0

def main():
    print("\n")
    print("╔" + "="*68 + "╗")
    print("║" + "DATASET ANALYSIS & PROBLEM IDENTIFICATION".center(68) + "║")
    print("╚" + "="*68 + "╝")
    
    status_vitaldb = analyze_vitaldb()
    status_synthetic = analyze_synthetic()
    status_wesad = analyze_wesad()
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    
    all_ready = status_vitaldb and status_synthetic and status_wesad
    
    print(f"\n1. VitalDB:    {'✅ READY' if status_vitaldb else '❌ NEEDS FIX'}")
    print(f"2. Synthetic:  {'✅ READY' if status_synthetic else '⚠️  NEEDS GENERATION'}")
    print(f"3. WESAD:      {'✅ READY' if status_wesad else '❌ NEEDS PROCESSING'}")
    
    if all_ready:
        print("\n✅ ALL DATASETS READY - CAN START SSL TRAINING")
    else:
        print("\n⚠️  DATASETS NOT READY - MUST FIX BEFORE TRAINING")
        print("\nRECOMMENDED FIXES (in order):")
        if not status_synthetic:
            print("  1. Generate synthetic training data (use src/step2_generate_synthetic.py)")
        if not status_wesad:
            print("  2. Extract WESAD PPG signals (use src/step4_standardize_datasets.py)")
    
    print("\n" + "="*70)

if __name__ == "__main__":
    main()
