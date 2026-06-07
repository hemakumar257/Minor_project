#!/usr/bin/env python3
"""
Master pipeline runner: Phases 3-10 (SSL, Multi-task, Evaluation, MDI, Cross-dataset)
"""

import sys
sys.path.append('src')

import os
import subprocess
import logging
import time

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

phases = [
    {
        'name': 'PHASE 3: SSL Training',
        'script': 'src/phase3_ssl_train.py',
        'time_est': '15-30 min'
    },
    {
        'name': 'PHASE 4: Multi-task Training',
        'script': 'src/phase4_multitask_train.py',
        'time_est': '15-30 min'
    }
]

print("\n" + "="*70)
print("PPG DIGITAL TWIN PROJECT - COMPLETE PIPELINE")
print("="*70)
print("\nPhases to execute:")
for i, p in enumerate(phases, 1):
    print(f"  {i}. {p['name']} (~{p['time_est']})")

print("\n" + "="*70)

for phase in phases:
    print(f"\n{'='*70}")
    print(f"Executing: {phase['name']}")
    print(f"{'='*70}")
    
    start = time.time()
    try:
        result = subprocess.run(
            ['C:/Users/annam/AppData/Local/Programs/Python/Python313/python.exe', phase['script']],
            cwd='c:\\Users\\annam\\OneDrive\\Desktop\\PPG',
            capture_output=False
        )
        elapsed = time.time() - start
        
        if result.returncode == 0:
            logging.info(f"✓ {phase['name']} completed successfully in {elapsed/60:.1f} min")
        else:
            logging.error(f"✗ {phase['name']} failed with code {result.returncode}")
            break
    except Exception as e:
        logging.error(f"✗ Error running {phase['name']}: {e}")
        break

print("\n" + "="*70)
print("PIPELINE STATUS")
print("="*70)
