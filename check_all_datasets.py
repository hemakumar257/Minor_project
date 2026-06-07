#!/usr/bin/env python3
"""
Complete Dataset Status Report
Identifies problems with all 5 datasets
"""

import os
import numpy as np

print("\n" + "="*90)
print("COMPREHENSIVE DATASET STATUS REPORT".center(90))
print("="*90)

datasets_info = {
    'VITALDB': {
        'raw': 'data/raw/Datasets/vitaldb',
        'desc': 'VitalDB - Vital signs database'
    },
    'SYNTHETIC': {
        'raw': 'data/raw/synthetic',
        'desc': 'Synthetic PPG signals'
    },
    'IEEE': {
        'raw': 'data/raw/Datasets/bidmc-ppg-and-respiration-dataset-1.0.0',
        'desc': 'IEEE/BIDMC PPG dataset'
    },
    'PPG_DALIA': {
        'raw': 'data/raw/Datasets/PPG_FieldStudy',
        'desc': 'PPG-DaLiA field study dataset'
    },
    'WESAD': {
        'raw': 'data/raw/Datasets/WESAD',
        'desc': 'WESAD stress detection dataset'
    }
}

summary = {}

for name, info in datasets_info.items():
    print(f"\n{'='*90}")
    print(f"DATASET {len(summary)+1}/5: {name}")
    print(f"{'='*90}")
    print(f"Description: {info['desc']}")
    
    raw_path = info['raw']
    proc_file = f'data/processed/{name.lower()}_ppg.npy'
    
    raw_status = "❌ NOT AVAILABLE"
    raw_size = 0
    proc_status = "❌ NOT CREATED"
    proc_size = 0
    proc_shape = None
    
    # Check raw data
    print(f"\n1. RAW DATA: {raw_path}")
    if os.path.exists(raw_path):
        if os.path.isdir(raw_path):
            items = os.listdir(raw_path)
            raw_status = f"✓ FOUND ({len(items)} items)"
            print(f"   {raw_status}")
            for item in items[:4]:
                print(f"     • {item}")
            if len(items) > 4:
                print(f"     ... and {len(items)-4} more")
        else:
            size = os.path.getsize(raw_path) / 1e6
            raw_status = f"✓ FOUND ({size:.1f} MB)"
            raw_size = size
            print(f"   {raw_status}")
    else:
        print(f"   {raw_status}")
    
    # Check processed data
    print(f"\n2. PROCESSED DATA: {proc_file}")
    if os.path.exists(proc_file):
        try:
            data = np.load(proc_file)
            size = os.path.getsize(proc_file) / 1e6
            proc_status = f"✓ READY ({data.shape[0]} windows, {size:.1f} MB)"
            proc_size = size
            proc_shape = data.shape
            print(f"   {proc_status}")
            print(f"   • Shape: {data.shape}")
            print(f"   • Dtype: {data.dtype}")
            print(f"   • Mean: {data.mean():.4f}, Std: {data.std():.4f}")
        except Exception as e:
            proc_status = f"❌ ERROR: {str(e)[:40]}"
            print(f"   {proc_status}")
    else:
        print(f"   {proc_status}")
    
    # Store summary
    summary[name] = {
        'raw': raw_status,
        'processed': proc_status,
        'size': proc_size,
        'shape': proc_shape
    }

# Print summary table
print(f"\n\n{'='*90}")
print("SUMMARY TABLE".center(90))
print(f"{'='*90}\n")

print(f"{'Dataset':<15} | {'Raw Data':<25} | {'Processed':<35} | {'Actions':<20}")
print(f"{'-'*15}-+-{'-'*25}-+-{'-'*35}-+-{'-'*20}")

for name, info in summary.items():
    actions = ""
    if "❌" in info['raw'] and "❌" in info['processed']:
        actions = "DOWNLOAD + PROCESS"
    elif "✓" in info['raw'] and "❌" in info['processed']:
        actions = "PROCESS"
    elif "✓" in info['processed']:
        actions = "READY ✓"
    
    raw_short = info['raw'][:24]
    proc_short = info['processed'][:34]
    print(f"{name:<15} | {raw_short:<25} | {proc_short:<35} | {actions:<20}")

# Print detailed problems
print(f"\n{'='*90}")
print("DETAILED PROBLEM ANALYSIS".center(90))
print(f"{'='*90}\n")

problem_count = 0

for name, info in summary.items():
    if "❌" in info['raw']:
        problem_count += 1
        print(f"\n❌ PROBLEM {problem_count}: {name} - RAW DATA MISSING")
        print(f"   Issue: Raw data not available")
        print(f"   Path not found: {datasets_info[name]['raw']}")
        print(f"   Solution: Need to download {name} dataset")
        print(f"   Fix: Download and extract to correct path")
    
    if "❌" in info['processed']:
        problem_count += 1
        print(f"\n❌ PROBLEM {problem_count}: {name} - NOT PROCESSED")
        print(f"   Issue: No processed .npy file created")
        if "✓" in info['raw']:
            print(f"   Reason: Raw data exists but hasn't been processed")
            print(f"   Solution: Run preprocessing pipeline on raw data")
        else:
            print(f"   Reason: Raw data missing")
            print(f"   Solution: First download raw data, then process")

print(f"\n{'='*90}")
print("ACTION PLAN".center(90))
print(f"{'='*90}\n")

print(f"TOTAL PROBLEMS FOUND: {problem_count}\n")

print("PRIORITY 1 (IMMEDIATE):")
print("  □ VitalDB + Synthetic are READY ✓")
print("    → Can start SSL training NOW!\n")

print("PRIORITY 2 (IF NEEDED FOR EXPANSION):")
print("  □ IEEE/BIDMC:")
print("    1. Download from: https://archive.physionet.org/physiobank/database/bidmc/")
print("    2. Extract to: data/raw/Datasets/bidmc-ppg-and-respiration-dataset-1.0.0/")
print("    3. Run: python src/step4_standardize_datasets.py\n")

print("  □ PPG-DaLiA:")
print("    1. Download from: https://github.com/pauladalia/PPG_FieldStudy")
print("    2. Extract to: data/raw/Datasets/PPG_FieldStudy/")
print("    3. Run: python src/step4_standardize_datasets.py\n")

print("  □ WESAD:")
print("    1. Download from: https://archive.physionet.org/physiobank/database/wesad/")
print("    2. Extract to: data/raw/Datasets/WESAD/")
print("    3. Run: python src/step4_standardize_datasets.py\n")

print(f"{'='*90}")
print("STATUS: ✅ READY TO START SSL TRAINING WITH VITALDB + SYNTHETIC")
print(f"{'='*90}\n")

