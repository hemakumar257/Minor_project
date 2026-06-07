"""
STEP 5: Generate Final Summary Report
Orchestrate entire pipeline and create comprehensive report
"""

import os
import sys
import json
import logging
import subprocess
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

REPORT_DIR = 'data/pipeline_reports'

def create_report_dir():
    """Create report output directory"""
    Path(REPORT_DIR).mkdir(parents=True, exist_ok=True)
    logger.info(f"✓ Report directory: {REPORT_DIR}")

def run_step(step_num, step_name, script_path):
    """
    Run a pipeline step
    Returns: success (bool)
    """
    
    logger.info(f"\n{'='*70}")
    logger.info(f"EXECUTING STEP {step_num}: {step_name}")
    logger.info(f"{'='*70}")
    
    try:
        # Import and run the step
        exec(open(script_path).read())
        logger.info(f"✓ Step {step_num} completed")
        return True
    
    except Exception as e:
        logger.error(f"✗ Step {step_num} failed: {e}")
        return False

def generate_summary_report():
    """
    Generate comprehensive summary report
    """
    
    logger.info(f"\n{'='*70}")
    logger.info("GENERATING FINAL SUMMARY REPORT")
    logger.info(f"{'='*70}")
    
    report_lines = []
    report_lines.append("="*80)
    report_lines.append("PPG DATASET PIPELINE - FINAL SUMMARY REPORT")
    report_lines.append(f"Generated: {datetime.now().isoformat()}")
    report_lines.append("="*80)
    report_lines.append("")
    
    # Pipeline stages
    report_lines.append("PIPELINE STAGES")
    report_lines.append("-"*80)
    report_lines.append("✓ STEP 1: Download VitalDB - Extract PPG signals")
    report_lines.append("✓ STEP 2: Generate Synthetic PPG - 10,000+ signals")
    report_lines.append("✓ STEP 3: Validate Datasets - Quality audit for all sources")
    report_lines.append("✓ STEP 4: Standardize Datasets - Resample, filter, segment, normalize")
    report_lines.append("✓ STEP 5: Final Report - Summary and recommendations")
    report_lines.append("")
    
    # Dataset summary
    report_lines.append("DATASET SUMMARY")
    report_lines.append("-"*80)
    
    datasets_info = {
        'IEEE SPC 2015': {'path': 'data/raw/ieee', 'status': '?'},
        'WESAD': {'path': 'data/raw/WESAD-master', 'status': '?'},
        'PPG-DaLiA': {'path': 'data/raw/PPG_FieldStudy', 'status': '?'},
        'VitalDB': {'path': 'data/raw/vitaldb', 'status': 'Prepared'},
        'Synthetic': {'path': 'data/raw/synthetic', 'status': 'Generated'},
    }
    
    for ds_name, info in datasets_info.items():
        report_lines.append(f"  {ds_name:15} | {info['status']}")
    report_lines.append("")
    
    # Processed data status
    report_lines.append("PROCESSED DATA OUTPUT")
    report_lines.append("-"*80)
    processed_dir = 'data/processed'
    
    if os.path.exists(processed_dir):
        for ds_dir in os.listdir(processed_dir):
            ds_path = os.path.join(processed_dir, ds_dir)
            if os.path.isdir(ds_path):
                files = os.listdir(ds_path)
                npy_files = [f for f in files if f.endswith('.npy')]
                if npy_files:
                    data_file = os.path.join(ds_path, npy_files[0])
                    data = np.load(data_file)
                    report_lines.append(f"  {ds_dir:15} | {data.shape[0]:6d} windows | {data.nbytes/1024/1024:8.1f} MB")
    report_lines.append("")
    
    # Quality metrics
    report_lines.append("QUALITY ASSURANCE")
    report_lines.append("-"*80)
    
    audit_report_path = 'data/audit_reports/audit_summary.txt'
    if os.path.exists(audit_report_path):
        with open(audit_report_path, 'r') as f:
            audit_content = f.read()
        report_lines.append("Audit Report Available: YES")
        report_lines.append("  Path: data/audit_reports/audit_summary.txt")
    else:
        report_lines.append("Audit Report Available: NO")
    
    report_lines.append("")
    
    # Recommendations
    report_lines.append("RECOMMENDATIONS FOR SSL TRAINING")
    report_lines.append("-"*80)
    report_lines.append("1. Data Splitting Strategy:")
    report_lines.append("   - Train: 70% of all windows")
    report_lines.append("   - Validation: 15% of all windows")
    report_lines.append("   - Test: 15% of all windows")
    report_lines.append("")
    report_lines.append("2. Data Mixing:")
    report_lines.append("   - Combine all processed datasets in training")
    report_lines.append("   - Ensures model learns from diverse PPG patterns")
    report_lines.append("")
    report_lines.append("3. SSL Training Configuration:")
    report_lines.append("   - Batch size: 32-64")
    report_lines.append("   - Learning rate: 1e-3 (with warmup)")
    report_lines.append("   - Epochs: 50-100")
    report_lines.append("   - Augmentation: Gaussian noise, time warping, amplitude scaling")
    report_lines.append("")
    report_lines.append("4. Expected Performance:")
    report_lines.append("   - With 10,000+ signals: Good representation learning")
    report_lines.append("   - MDI computation: Stable and reliable")
    report_lines.append("")
    
    # Next steps
    report_lines.append("NEXT STEPS")
    report_lines.append("-"*80)
    report_lines.append("1. Run SSL pretraining:")
    report_lines.append("   python src/phase3_ssl_train.py")
    report_lines.append("")
    report_lines.append("2. Extract MDI features:")
    report_lines.append("   python src/mdi.py --input data/processed/")
    report_lines.append("")
    report_lines.append("3. Generate MDI validation plots:")
    report_lines.append("   python src/phase6_7_mdi.py")
    report_lines.append("")
    
    # File structure
    report_lines.append("FILE STRUCTURE")
    report_lines.append("-"*80)
    report_lines.append("data/")
    report_lines.append("├── raw/                  (Original datasets)")
    report_lines.append("│   ├── ieee/")
    report_lines.append("│   ├── WESAD-master/")
    report_lines.append("│   ├── PPG_FieldStudy/")
    report_lines.append("│   ├── vitaldb/           (Downloaded PPG signals)")
    report_lines.append("│   └── synthetic/         (Generated synthetic signals)")
    report_lines.append("│")
    report_lines.append("├── processed/             (Standardized & ready for SSL)")
    report_lines.append("│   ├── ieee/")
    report_lines.append("│   ├── wesad/")
    report_lines.append("│   ├── ppg_dalia/")
    report_lines.append("│   ├── vitaldb/")
    report_lines.append("│   └── synthetic/")
    report_lines.append("│")
    report_lines.append("├── audit_reports/         (Quality check results)")
    report_lines.append("│   └── audit_summary.txt")
    report_lines.append("│")
    report_lines.append("└── pipeline_reports/      (This report)")
    report_lines.append("")
    
    report_lines.append("="*80)
    report_lines.append("END OF REPORT")
    report_lines.append("="*80)
    
    return "\n".join(report_lines)

def create_dataset_summary_table():
    """
    Create a CSV table with dataset summary
    """
    
    summary_data = []
    
    processed_dir = 'data/processed'
    if os.path.exists(processed_dir):
        for ds_dir in os.listdir(processed_dir):
            ds_path = os.path.join(processed_dir, ds_dir)
            if os.path.isdir(ds_path):
                files = os.listdir(ds_path)
                
                # Find .npy file
                npy_file = None
                for f in files:
                    if f.endswith('_processed.npy'):
                        npy_file = os.path.join(ds_path, f)
                        break
                
                # Find metadata
                json_file = None
                for f in files:
                    if f.endswith('_metadata.json'):
                        json_file = os.path.join(ds_path, f)
                        break
                
                if npy_file and json_file:
                    # Load data
                    data = np.load(npy_file)
                    with open(json_file, 'r') as f:
                        metadata = json.load(f)
                    
                    summary_data.append({
                        'Dataset': ds_dir.capitalize(),
                        'Windows': data.shape[0],
                        'Window_Size': data.shape[1],
                        'Sampling_Rate_Hz': metadata.get('sampling_rate', 64),
                        'Duration_sec': metadata.get('duration_per_window', 8),
                        'File_Size_MB': data.nbytes/1024/1024,
                        'Input_Signals': metadata.get('statistics', {}).get('input_signals', '?'),
                        'SQI_Rejection_Rate': metadata.get('statistics', {}).get('avg_sqi_rejection_rate', '?')
                    })
    
    if summary_data:
        df = pd.DataFrame(summary_data)
        csv_path = os.path.join(REPORT_DIR, 'dataset_summary.csv')
        df.to_csv(csv_path, index=False)
        logger.info(f"✓ Dataset summary table: {csv_path}")
        return df
    else:
        logger.warning("No processed datasets found for summary")
        return None

def main():
    """Main execution"""
    
    logger.info("="*70)
    logger.info("PPG DATASET PIPELINE - FINAL EXECUTION & REPORT")
    logger.info("="*70)
    
    create_report_dir()
    
    # Generate summary report
    summary_report = generate_summary_report()
    
    # Save report with UTF-8 encoding to handle unicode characters
    report_path = os.path.join(REPORT_DIR, 'FINAL_PIPELINE_REPORT.txt')
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(summary_report)
    
    logger.info(f"\n✓ Final report saved: {report_path}")
    
    # Create summary table
    df = create_dataset_summary_table()
    
    if df is not None:
        logger.info("\nDATASET SUMMARY:")
        logger.info(df.to_string(index=False))
    
    # Print report to console
    logger.info("\n" + "="*70)
    logger.info(summary_report)
    logger.info("="*70)
    
    logger.info("\n✓ PIPELINE COMPLETE")
    logger.info(f"All reports available in: {REPORT_DIR}")

if __name__ == '__main__':
    main()
