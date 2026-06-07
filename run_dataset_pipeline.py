"""
MASTER ORCHESTRATION SCRIPT
Run complete dataset pipeline: VitalDB + Synthetic + Audit + Standardization + Report
"""

import os
import sys
import logging
import subprocess
from datetime import datetime
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

STEPS = [
    {
        'num': 1,
        'name': 'Download VitalDB',
        'script': 'src/step1_download_vitaldb.py',
        'description': 'Download VitalDB dataset and extract PPG signals'
    },
    {
        'num': 2,
        'name': 'Generate Synthetic PPG',
        'script': 'src/step2_generate_synthetic.py',
        'description': 'Generate 10,000+ synthetic PPG signals with realistic variations'
    },
    {
        'num': 3,
        'name': 'Validate Datasets',
        'script': 'src/step3_validate_datasets.py',
        'description': 'Comprehensive quality audit of all datasets'
    },
    {
        'num': 4,
        'name': 'Standardize Datasets',
        'script': 'src/step4_standardize_datasets.py',
        'description': 'Resample, filter, segment, normalize all datasets'
    },
    {
        'num': 5,
        'name': 'Generate Final Report',
        'script': 'src/step5_final_report.py',
        'description': 'Create comprehensive summary report'
    }
]

def print_banner():
    """Print banner"""
    logger.info("="*80)
    logger.info("  PPG DATASET PIPELINE - COMPLETE EXECUTION")
    logger.info("  SSL + MDI Focused Data Preparation")
    logger.info("="*80)
    logger.info("")

def print_steps():
    """Print available steps"""
    logger.info("AVAILABLE STEPS:")
    for step in STEPS:
        logger.info(f"  {step['num']}. {step['name']}")
        logger.info(f"     {step['description']}")
    logger.info("")

def run_step(step_config):
    """
    Run a single pipeline step
    Returns: success (bool)
    """
    
    step_num = step_config['num']
    step_name = step_config['name']
    script_path = step_config['script']
    
    logger.info(f"\n{'='*80}")
    logger.info(f"STEP {step_num}: {step_name}")
    logger.info(f"{'='*80}")
    
    if not os.path.exists(script_path):
        logger.error(f"✗ Script not found: {script_path}")
        return False
    
    try:
        # Run as subprocess to isolate each step
        result = subprocess.run(
            [sys.executable, script_path],
            capture_output=False,
            check=True,
            cwd='.'
        )
        
        logger.info(f"✓ Step {step_num} completed successfully")
        return True
    
    except subprocess.CalledProcessError as e:
        logger.error(f"✗ Step {step_num} failed with exit code {e.returncode}")
        return False
    
    except Exception as e:
        logger.error(f"✗ Step {step_num} failed: {e}")
        return False

def run_all_steps():
    """Run all steps in sequence"""
    
    results = {}
    
    for step in STEPS:
        step_num = step['num']
        success = run_step(step)
        results[step_num] = {
            'name': step['name'],
            'success': success
        }
        
        if not success:
            logger.warning(f"Step {step_num} failed. Continue with remaining steps? (y/n)")
            # In batch mode, continue anyway
    
    return results

def print_results_summary(results):
    """Print summary of results"""
    
    logger.info(f"\n{'='*80}")
    logger.info("PIPELINE EXECUTION SUMMARY")
    logger.info("="*80)
    
    for step_num in sorted(results.keys()):
        result = results[step_num]
        status = "✓ PASS" if result['success'] else "✗ FAIL"
        logger.info(f"  Step {step_num}: {result['name']:30} [{status}]")
    
    all_passed = all(r['success'] for r in results.values())
    
    logger.info("")
    if all_passed:
        logger.info("✓ ALL STEPS COMPLETED SUCCESSFULLY")
        logger.info("")
        logger.info("NEXT STEPS:")
        logger.info("  1. Review final report: data/pipeline_reports/FINAL_PIPELINE_REPORT.txt")
        logger.info("  2. Check audit results: data/audit_reports/audit_summary.txt")
        logger.info("  3. Inspect processed data: data/processed/")
        logger.info("  4. Begin SSL training: python src/phase3_ssl_train.py")
    else:
        logger.warning("⚠️  SOME STEPS FAILED - Check logs above")
    
    logger.info("="*80)

def main():
    """Main execution"""
    
    print_banner()
    print_steps()
    
    # Run all steps
    logger.info("Starting pipeline execution...")
    results = run_all_steps()
    
    # Print summary
    print_results_summary(results)

if __name__ == '__main__':
    main()
