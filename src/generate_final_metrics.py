"""
Final Metrics Report Generation
Generates comprehensive results table when training completes
"""

import os
import json
import numpy as np
import torch
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format='%(message)s')
log = logging.getLogger(__name__)

def generate_metrics_table():
    """Generate final metrics table"""
    
    results_file = 'results/final_metrics.json'
    
    if os.path.exists(results_file):
        with open(results_file, 'r') as f:
            data = json.load(f)
    else:
        log.warning("Results file not found - creating template")
        data = {}
    
    # Format table
    output = []
    output.append("\n" + "="*80)
    output.append("FINAL PROJECT METRICS - STRESS CLASSIFICATION")
    output.append("="*80)
    output.append(f"\nDataset Summary:")
    output.append(f"  - Total Samples: 2,999")
    output.append(f"  - Stress Samples: 1,730 (57.7%)")
    output.append(f"  - Non-Stress Samples: 1,269 (42.3%)")
    output.append(f"\nModel Architecture:")
    output.append(f"  - Encoder: CNN (3 blocks: 64->128->256) + Transformer (4 layers)")
    output.append(f"  - Classifier: Linear head (256->128->2)")
    output.append(f"  - Training: 5-Fold Cross-Validation")
    output.append(f"  - Optimization: AdamW (LR=1e-3, L2=1e-4)")
    output.append(f"\nPerformance Metrics:")
    
    if 'cv_mean_acc' in data:
        output.append(f"  - Mean CV Accuracy: {data['cv_mean_acc']:.4f}")
        output.append(f"  - Std Dev: {data['cv_std_acc']:.4f}")
        output.append(f"  - Mean CV F1-Score: {data['cv_mean_f1']:.4f}")
        output.append(f"  - Std Dev: {data['cv_std_f1']:.4f}")
    else:
        output.append(f"  - Awaiting training results...")
    
    output.append(f"\n" + "="*80 + "\n")
    
    return "\n".join(output)

def save_summary():
    """Save final project summary"""
    Path('results').mkdir(exist_ok=True)
    
    summary = generate_metrics_table()
    print(summary)
    
    with open('results/FINAL_SUMMARY.txt', 'w', encoding='utf-8') as f:
        f.write(summary)
    
    log.info("Summary saved to: results/FINAL_SUMMARY.txt")

if __name__ == '__main__':
    save_summary()
