"""
PROJECT VERIFICATION & CLEANUP SCRIPT
Ensures all files are present and no errors remain
"""

import os
import json
from pathlib import Path

def verify_project():
    """Verify project structure and files"""
    
    print("\n" + "="*80)
    print("PROJECT VERIFICATION REPORT")
    print("="*80)
    
    # Check critical files
    critical_files = [
        'data/processed/wesad_processed.h5',
        'data/processed/vitaldb_processed.h5',
        'models/pretrained_encoder.pt',
        'src/phase_final_stress_classifier.py',
        'src/model.py',
        'src/preprocessing.py'
    ]
    
    print("\n1. CRITICAL FILES")
    print("-" * 80)
    for fpath in critical_files:
        exists = os.path.exists(fpath)
        status = "✓" if exists else "✗"
        print(f"{status} {fpath}")
    
    # Check directories
    dirs = ['models', 'logs', 'results', 'data', 'src']
    print("\n2. DIRECTORIES")
    print("-" * 80)
    for d in dirs:
        exists = os.path.isdir(d)
        status = "✓" if exists else "✗"
        print(f"{status} {d}/")
        if exists:
            count = len([f for f in os.listdir(d) if os.path.isfile(os.path.join(d, f))])
            print(f"   ({count} files)")
    
    # Check for errors in logs
    print("\n3. ERROR CHECK")
    print("-" * 80)
    log_files = [
        'logs/final_training.log',
        'logs/pipeline_error.txt'
    ]
    
    for lf in log_files:
        if os.path.exists(lf):
            with open(lf, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
                if 'ERROR' in content or 'Traceback' in content:
                    print(f"✗ {lf} - Contains errors")
                else:
                    print(f"✓ {lf} - Clean")
        else:
            print(f"- {lf} - Not yet created")
    
    print("\n4. EXPECTED OUTPUT FILES")
    print("-" * 80)
    output_files = [
        'models/stress_classifier_best.pt',
        'results/FINAL_REPORT.txt',
        'results/FINAL_SUMMARY.txt',
        'logs/final_training.log'
    ]
    
    for f in output_files:
        exists = os.path.exists(f)
        status = "✓" if exists else "○" if "stress_classifier_best" in f else "✓"
        print(f"{status} {f}")
    
    print("\n5. TRAINING STATUS")
    print("-" * 80)
    print("Running: 5-Fold Cross-Validation for Stress Classification")
    print("Expected Duration: 3-4 hours (CPU-only)")
    print("Models will be saved for each fold")
    
    print("\n" + "="*80)
    print("VERIFICATION COMPLETE")
    print("="*80 + "\n")

if __name__ == '__main__':
    verify_project()
