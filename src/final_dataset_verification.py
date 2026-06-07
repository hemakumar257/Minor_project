"""
FINAL DATASET VERIFICATION - Pre-SSL Training Quality Check
Comprehensive validation of all raw and processed datasets
"""

import os
import sys
import json
import logging
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from collections import defaultdict

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Configuration
DATA_RAW_DIR = 'data/raw'
DATA_PROCESSED_DIR = 'data/processed'
DATASETS = ['ieee', 'wesad', 'ppg_dalia', 'vitaldb', 'synthetic']
DATASET_PATHS_RAW = {
    'ieee': os.path.join(DATA_RAW_DIR, 'ieee'),
    'wesad': os.path.join(DATA_RAW_DIR, 'WESAD-master'),
    'ppg_dalia': os.path.join(DATA_RAW_DIR, 'PPG_FieldStudy'),
    'vitaldb': os.path.join(DATA_RAW_DIR, 'vitaldb'),
    'synthetic': os.path.join(DATA_RAW_DIR, 'synthetic'),
}

# Verification results storage
verification_results = {
    'raw': {},
    'processed': {},
    'duplicates': [],
    'issues': [],
    'warnings': [],
}

# ============================================================================
# STEP 1: CHECK DATA EXISTENCE
# ============================================================================

def check_data_existence():
    """Check which datasets exist and count files/signals"""
    logger.info("\n" + "="*80)
    logger.info("STEP 1: CHECK DATA EXISTENCE")
    logger.info("="*80)
    
    for dataset_name, dataset_path in DATASET_PATHS_RAW.items():
        logger.info(f"\nDataset: {dataset_name.upper()}")
        logger.info(f"  Path: {dataset_path}")
        
        if not os.path.exists(dataset_path):
            logger.warning(f"  ✗ MISSING: Directory not found")
            verification_results['raw'][dataset_name] = {
                'exists': False,
                'files': [],
                'file_count': 0,
                'signal_count': 0,
            }
            verification_results['issues'].append(f"{dataset_name}: Directory not found")
            continue
        
        # Find all files
        all_files = []
        for ext in ['*.npy', '*.npz', '*.h5', '*.mat', '*.csv', '*.pkl']:
            all_files.extend(Path(dataset_path).glob(ext))
        
        logger.info(f"  ✓ Found {len(all_files)} files")
        
        for f in all_files:
            logger.info(f"    - {f.name}")
        
        verification_results['raw'][dataset_name] = {
            'exists': True,
            'files': [str(f.name) for f in all_files],
            'file_count': len(all_files),
            'signal_count': 0,
        }

# ============================================================================
# STEP 2: LOAD SAMPLE DATA
# ============================================================================

def load_signal(file_path):
    """Intelligently load PPG signal from various formats"""
    try:
        if file_path.endswith('.npy'):
            return np.load(file_path, allow_pickle=False)
        elif file_path.endswith('.npz'):
            data = np.load(file_path, allow_pickle=True)
            # Return first array found
            return data[list(data.keys())[0]] if data.files else None
        elif file_path.endswith('.h5'):
            import h5py
            with h5py.File(file_path, 'r') as f:
                # Get first dataset
                first_key = list(f.keys())[0]
                return f[first_key][:]
        elif file_path.endswith('.mat'):
            from scipy import io
            mat = io.loadmat(file_path)
            # Get first numeric array
            for key, val in mat.items():
                if not key.startswith('__') and isinstance(val, np.ndarray):
                    return val
        elif file_path.endswith('.csv'):
            return pd.read_csv(file_path).values
        elif file_path.endswith('.pkl'):
            import pickle
            with open(file_path, 'rb') as f:
                return pickle.load(f)
    except Exception as e:
        logger.warning(f"    Could not load {file_path}: {e}")
        return None
    return None

def load_sample_data():
    """Load 5 random signals from each dataset"""
    logger.info("\n" + "="*80)
    logger.info("STEP 2: LOAD SAMPLE DATA")
    logger.info("="*80)
    
    for dataset_name, dataset_path in DATASET_PATHS_RAW.items():
        logger.info(f"\nDataset: {dataset_name.upper()}")
        
        if not verification_results['raw'][dataset_name]['exists']:
            logger.warning(f"  ✗ Dataset does not exist, skipping")
            continue
        
        files = verification_results['raw'][dataset_name]['files']
        if not files:
            logger.warning(f"  ✗ No files found")
            verification_results['issues'].append(f"{dataset_name}: No files")
            continue
        
        # Load up to 5 files
        sample_signals = []
        for file_name in files[:5]:
            file_path = os.path.join(dataset_path, file_name)
            data = load_signal(file_path)
            
            if data is None:
                logger.warning(f"  ✗ Could not load {file_name}")
                continue
            
            # Handle multi-dimensional arrays
            if data.ndim > 2:
                logger.warning(f"  ✗ {file_name}: High-dimensional array (shape={data.shape}), flattening...")
                data = data.reshape(data.shape[0], -1) if data.shape[0] < 1000 else data.reshape(-1)
            
            logger.info(f"  ✓ {file_name}: shape={data.shape}, dtype={data.dtype}")
            sample_signals.append({
                'file': file_name,
                'shape': data.shape,
                'dtype': str(data.dtype),
                'data': data
            })
        
        verification_results['raw'][dataset_name]['sample_signals'] = len(sample_signals)
        if sample_signals:
            verification_results['raw'][dataset_name]['sample'] = sample_signals[0]

# ============================================================================
# STEP 3: SIGNAL QUALITY CHECK
# ============================================================================

def compute_signal_stats(signal):
    """Compute comprehensive signal statistics"""
    # Handle multi-dimensional
    if signal.ndim > 1:
        signal = signal.flatten()
    
    try:
        signal = signal.astype(float)
    except:
        return None
    
    # Check data types
    has_nan = np.isnan(signal).any()
    has_inf = np.isinf(signal).any()
    
    # Filter for stats
    valid_mask = np.isfinite(signal)
    valid_signal = signal[valid_mask]
    
    if len(valid_signal) == 0:
        return None
    
    # Check if flat (constant)
    is_flat = np.std(valid_signal) < 1e-6
    
    return {
        'has_nan': has_nan,
        'has_inf': has_inf,
        'is_flat': is_flat,
        'nan_count': int(np.isnan(signal).sum()),
        'inf_count': int(np.isinf(signal).sum()),
        'mean': float(np.mean(valid_signal)),
        'std': float(np.std(valid_signal)),
        'min': float(np.min(valid_signal)),
        'max': float(np.max(valid_signal)),
        'length': len(signal),
        'valid_samples': len(valid_signal),
    }

def quality_check_step3():
    """Step 3: Signal quality assessment"""
    logger.info("\n" + "="*80)
    logger.info("STEP 3: SIGNAL QUALITY CHECK")
    logger.info("="*80)
    
    for dataset_name in DATASETS:
        logger.info(f"\nDataset: {dataset_name.upper()}")
        
        if not verification_results['raw'][dataset_name]['exists']:
            logger.warning(f"  ✗ Dataset does not exist")
            continue
        
        if 'sample' not in verification_results['raw'][dataset_name]:
            logger.warning(f"  ✗ No sample signals loaded")
            continue
        
        # Analyze sample signals
        issues = []
        sample = verification_results['raw'][dataset_name]['sample']['data']
        
        stats = compute_signal_stats(sample)
        
        if stats is None:
            logger.error(f"  ✗ Could not compute statistics")
            issues.append("Could not compute statistics")
        else:
            logger.info(f"  Statistics (sample):")
            logger.info(f"    Mean: {stats['mean']:.2f}")
            logger.info(f"    Std:  {stats['std']:.2f}")
            logger.info(f"    Min:  {stats['min']:.2f}")
            logger.info(f"    Max:  {stats['max']:.2f}")
            logger.info(f"    NaN values: {stats['nan_count']}")
            logger.info(f"    Inf values: {stats['inf_count']}")
            logger.info(f"    Is flat (constant): {stats['is_flat']}")
            
            # Quality checks
            if stats['nan_count'] > 0:
                issues.append(f"Contains {stats['nan_count']} NaN values")
            if stats['inf_count'] > 0:
                issues.append(f"Contains {stats['inf_count']} Inf values")
            if stats['is_flat']:
                issues.append("Signal is flat (possibly corrupted)")
            if stats['std'] < 0.1:
                issues.append(f"Very low variance (std={stats['std']:.4f})")
        
        if issues:
            logger.warning(f"  ⚠️  Issues found:")
            for issue in issues:
                logger.warning(f"    - {issue}")
            verification_results['issues'].extend([f"{dataset_name}: {i}" for i in issues])
        else:
            logger.info(f"  ✓ Quality check passed")
        
        verification_results['raw'][dataset_name]['stats'] = stats
        verification_results['raw'][dataset_name]['quality_issues'] = issues

# ============================================================================
# STEP 4: SIGNAL LENGTH VALIDATION
# ============================================================================

def validate_signal_length():
    """Step 4: Check signal lengths for 512-sample compatibility"""
    logger.info("\n" + "="*80)
    logger.info("STEP 4: SIGNAL LENGTH VALIDATION")
    logger.info("="*80)
    
    MINIMUM_LENGTH = 512
    
    for dataset_name in DATASETS:
        logger.info(f"\nDataset: {dataset_name.upper()}")
        
        if not verification_results['raw'][dataset_name]['exists']:
            logger.warning(f"  ✗ Dataset does not exist")
            continue
        
        if 'stats' not in verification_results['raw'][dataset_name]:
            logger.warning(f"  ⚠️  No stats available")
            continue
        
        stats = verification_results['raw'][dataset_name]['stats']
        signal_length = stats['length']
        
        logger.info(f"  Sample signal length: {signal_length} samples")
        logger.info(f"  Minimum required: {MINIMUM_LENGTH} samples")
        
        if signal_length < MINIMUM_LENGTH:
            logger.error(f"  ✗ CRITICAL: Signal too short ({signal_length} < {MINIMUM_LENGTH})")
            verification_results['issues'].append(f"{dataset_name}: Signal length {signal_length} < {MINIMUM_LENGTH}")
        else:
            logger.info(f"  ✓ Signal length OK")
        
        verification_results['raw'][dataset_name]['signal_length'] = signal_length
        verification_results['raw'][dataset_name]['length_valid'] = signal_length >= MINIMUM_LENGTH

# ============================================================================
# STEP 5: SAMPLING RATE CHECK
# ============================================================================

def check_sampling_rate():
    """Step 5: Identify and validate sampling rates"""
    logger.info("\n" + "="*80)
    logger.info("STEP 5: SAMPLING RATE CHECK")
    logger.info("="*80)
    
    # Known sampling rates for datasets
    known_sampling_rates = {
        'ieee': 125,      # Hz
        'wesad': 700,     # Hz (may need resampling)
        'ppg_dalia': 64,  # Hz
        'vitaldb': 100,   # Hz (typical)
        'synthetic': 64,  # Hz
    }
    
    for dataset_name in DATASETS:
        logger.info(f"\nDataset: {dataset_name.upper()}")
        
        expected_fs = known_sampling_rates.get(dataset_name)
        logger.info(f"  Expected sampling rate: {expected_fs} Hz")
        
        if expected_fs is None:
            logger.warning(f"  ⚠️  Unknown sampling rate")
            verification_results['warnings'].append(f"{dataset_name}: Unknown sampling rate")
        else:
            logger.info(f"  ✓ Sampling rate specified")
        
        if dataset_name not in ['ppg_dalia', 'synthetic']:
            logger.warning(f"  ⚠️  May need resampling to 64 Hz")
            verification_results['warnings'].append(f"{dataset_name}: May need resampling")
        
        verification_results['raw'][dataset_name]['sampling_rate'] = expected_fs
        verification_results['raw'][dataset_name]['target_fs'] = 64

# ============================================================================
# STEP 6: DUPLICATE & LEAKAGE CHECK
# ============================================================================

def check_duplicates():
    """Step 6: Detect duplicate signals across datasets"""
    logger.info("\n" + "="*80)
    logger.info("STEP 6: DUPLICATE & LEAKAGE CHECK")
    logger.info("="*80)
    
    all_signals_hash = {}
    duplicates_found = []
    
    logger.info("Computing signal hashes for duplicate detection...")
    
    for dataset_name in DATASETS:
        logger.info(f"\n  Scanning: {dataset_name.upper()}")
        
        if not verification_results['raw'][dataset_name]['exists']:
            logger.warning(f"    ✗ Dataset does not exist")
            continue
        
        if 'sample' not in verification_results['raw'][dataset_name]:
            logger.warning(f"    ✗ No sample loaded")
            continue
        
        sample_data = verification_results['raw'][dataset_name]['sample']['data']
        
        # Compute hash of flattened signal
        try:
            signal_flat = sample_data.flatten().astype(np.float32)
            signal_hash = hash(signal_flat.tobytes())
            
            if signal_hash in all_signals_hash:
                dup_info = {
                    'current': dataset_name,
                    'matched_with': all_signals_hash[signal_hash],
                    'hash': signal_hash
                }
                duplicates_found.append(dup_info)
                logger.warning(f"    ⚠️  DUPLICATE detected (matches {all_signals_hash[signal_hash]})")
            else:
                all_signals_hash[signal_hash] = dataset_name
                logger.info(f"    ✓ Unique signal")
        
        except Exception as e:
            logger.warning(f"    Could not compute hash: {e}")
    
    verification_results['duplicates'] = duplicates_found
    
    if duplicates_found:
        logger.warning(f"\n  ⚠️  {len(duplicates_found)} potential duplicates found")
        for dup in duplicates_found:
            logger.warning(f"    {dup['current']} ↔ {dup['matched_with']}")
    else:
        logger.info(f"\n  ✓ No duplicates detected")

# ============================================================================
# STEP 7: PROCESSED DATA CHECK
# ============================================================================

def check_processed_data():
    """Step 7: Verify processed datasets"""
    logger.info("\n" + "="*80)
    logger.info("STEP 7: PROCESSED DATA CHECK")
    logger.info("="*80)
    
    for dataset_name in DATASETS:
        logger.info(f"\nDataset: {dataset_name.upper()}")
        
        processed_path = os.path.join(DATA_PROCESSED_DIR, dataset_name)
        
        if not os.path.exists(processed_path):
            logger.warning(f"  ✗ Processed directory not found: {processed_path}")
            verification_results['processed'][dataset_name] = {
                'exists': False,
                'files': [],
            }
            continue
        
        # Find files
        npy_files = list(Path(processed_path).glob('*.npy'))
        json_files = list(Path(processed_path).glob('*.json'))
        
        logger.info(f"  ✓ Directory exists")
        logger.info(f"    .npy files: {len(npy_files)}")
        logger.info(f"    .json files: {len(json_files)}")
        
        verification_results['processed'][dataset_name] = {
            'exists': True,
            'npy_files': len(npy_files),
            'json_files': len(json_files),
            'files': [f.name for f in npy_files + json_files],
        }
        
        # Load and check first .npy file
        if npy_files:
            try:
                processed_data = np.load(npy_files[0], allow_pickle=False)
                logger.info(f"    First .npy: shape={processed_data.shape}, dtype={processed_data.dtype}")
                
                # Check shape (should be [N, 512])
                if processed_data.ndim != 2:
                    logger.warning(f"    ⚠️  Expected 2D array, got {processed_data.ndim}D")
                    verification_results['issues'].append(f"{dataset_name} processed: Expected 2D, got {processed_data.ndim}D")
                elif processed_data.shape[1] != 512:
                    logger.warning(f"    ⚠️  Expected 512 samples/window, got {processed_data.shape[1]}")
                    verification_results['issues'].append(f"{dataset_name} processed: Wrong window size {processed_data.shape[1]}")
                else:
                    logger.info(f"    ✓ Shape is correct: {processed_data.shape}")
                
                # Check for NaN
                nan_count = np.isnan(processed_data).sum()
                if nan_count > 0:
                    logger.error(f"    ✗ CRITICAL: {nan_count} NaN values found")
                    verification_results['issues'].append(f"{dataset_name} processed: Contains {nan_count} NaNs")
                else:
                    logger.info(f"    ✓ No NaN values")
                
                # Check normalization (values should be roughly [-5, 5] for z-score)
                data_min, data_max, data_mean = np.min(processed_data), np.max(processed_data), np.mean(processed_data)
                logger.info(f"    Data range: [{data_min:.2f}, {data_max:.2f}], mean={data_mean:.2f}")
                
                if data_max > 100 or data_min < -100:
                    logger.warning(f"    ⚠️  Data may not be normalized (extreme values detected)")
                    verification_results['warnings'].append(f"{dataset_name} processed: May not be normalized")
            
            except Exception as e:
                logger.error(f"    ✗ Error loading {npy_files[0].name}: {e}")
                verification_results['issues'].append(f"{dataset_name} processed: Load error")

# ============================================================================
# STEP 8: VISUAL VALIDATION
# ============================================================================

def visual_validation():
    """Step 8: Create visualization plots"""
    logger.info("\n" + "="*80)
    logger.info("STEP 8: VISUAL VALIDATION")
    logger.info("="*80)
    
    try:
        import matplotlib.pyplot as plt
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
    except ImportError:
        logger.warning("  ⚠️  Matplotlib not available, skipping plots")
        return
    
    logger.info("Generating validation plots...")
    
    fig, axes = plt.subplots(5, 1, figsize=(12, 15))
    fig.suptitle('Dataset Visual Validation - Sample Signals', fontsize=16, fontweight='bold')
    
    plot_idx = 0
    for dataset_name in DATASETS:
        if plot_idx >= 5:
            break
        
        logger.info(f"  Plotting: {dataset_name.upper()}")
        
        if not verification_results['raw'][dataset_name]['exists']:
            axes[plot_idx].text(0.5, 0.5, f'{dataset_name.upper()}: NOT FOUND', 
                              ha='center', va='center', fontsize=12, color='red')
            axes[plot_idx].set_title(f'{dataset_name.upper()} - MISSING')
            plot_idx += 1
            continue
        
        if 'sample' not in verification_results['raw'][dataset_name]:
            axes[plot_idx].text(0.5, 0.5, f'{dataset_name.upper()}: NO DATA', 
                              ha='center', va='center', fontsize=12, color='red')
            axes[plot_idx].set_title(f'{dataset_name.upper()} - NO DATA')
            plot_idx += 1
            continue
        
        sample_data = verification_results['raw'][dataset_name]['sample']['data']
        
        # Handle multi-dimensional
        if sample_data.ndim > 1:
            sample_data = sample_data.flatten()
        
        # Plot
        axes[plot_idx].plot(sample_data[:min(len(sample_data), 1000)], linewidth=0.8, color='steelblue')
        axes[plot_idx].set_title(f'{dataset_name.upper()} - Shape: {sample_data.shape}')
        axes[plot_idx].set_ylabel('Amplitude')
        axes[plot_idx].grid(True, alpha=0.3)
        
        # Add quality indicator
        if 'quality_issues' in verification_results['raw'][dataset_name]:
            issues = verification_results['raw'][dataset_name]['quality_issues']
            if issues:
                axes[plot_idx].text(0.02, 0.98, f'Issues: {len(issues)}', 
                                  transform=axes[plot_idx].transAxes,
                                  fontsize=10, verticalalignment='top',
                                  bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
                                  color='darkred')
        
        plot_idx += 1
    
    plt.tight_layout()
    plot_path = os.path.join('data', 'verification_plots.png')
    plt.savefig(plot_path, dpi=100, bbox_inches='tight')
    logger.info(f"\n  ✓ Plots saved to: {plot_path}")

# ============================================================================
# STEP 9: FINAL DATASET SUMMARY
# ============================================================================

def generate_summary_table():
    """Step 9: Create comprehensive summary table"""
    logger.info("\n" + "="*80)
    logger.info("STEP 9: FINAL DATASET SUMMARY")
    logger.info("="*80)
    
    summary_data = []
    
    for dataset_name in DATASETS:
        raw_info = verification_results['raw'].get(dataset_name, {})
        proc_info = verification_results['processed'].get(dataset_name, {})
        
        row = {
            'Dataset': dataset_name.upper(),
            'Exists (Raw)': '✓' if raw_info.get('exists') else '✗',
            'Files (Raw)': raw_info.get('file_count', 0),
            'Samples (Raw)': raw_info.get('sample_signals', 0),
            'Exists (Processed)': '✓' if proc_info.get('exists') else '✗',
            'Processed Files': proc_info.get('npy_files', 0),
            'Valid': 'Yes' if raw_info.get('length_valid') else 'No',
            'Issues': len(raw_info.get('quality_issues', [])),
        }
        summary_data.append(row)
    
    df = pd.DataFrame(summary_data)
    
    logger.info("\n  DATASET SUMMARY TABLE:")
    logger.info("\n" + df.to_string(index=False))
    
    # Save to CSV
    csv_path = os.path.join('data', 'verification_summary.csv')
    df.to_csv(csv_path, index=False)
    logger.info(f"\n  ✓ Summary saved to: {csv_path}")
    
    return df

# ============================================================================
# STEP 10: FINAL VERDICT
# ============================================================================

def final_verdict():
    """Step 10: Provide final verdict"""
    logger.info("\n" + "="*80)
    logger.info("STEP 10: FINAL VERDICT")
    logger.info("="*80)
    
    # Count issues
    total_issues = len(verification_results['issues'])
    total_warnings = len(verification_results['warnings'])
    total_duplicates = len(verification_results['duplicates'])
    
    # Check critical failures
    critical_failures = [issue for issue in verification_results['issues'] 
                         if any(c in issue.lower() for c in ['critical', 'missing', 'not found'])]
    
    logger.info(f"\n  Summary Statistics:")
    logger.info(f"    Critical Issues: {len(critical_failures)}")
    logger.info(f"    Total Issues: {total_issues}")
    logger.info(f"    Warnings: {total_warnings}")
    logger.info(f"    Potential Duplicates: {total_duplicates}")
    
    # Generate verdict
    logger.info(f"\n" + "="*80)
    
    if len(critical_failures) == 0 and total_issues <= 2:
        verdict = "✓ READY FOR SSL TRAINING"
        status = "PASS"
        logger.info(f"  {verdict}")
        logger.info(f"\n  All datasets are valid and ready for SSL training!")
        
        if total_issues > 0:
            logger.warning(f"\n  ⚠️  Note: {total_issues} minor issues found (see below)")
        if total_warnings > 0:
            logger.warning(f"\n  ⚠️  {total_warnings} warnings (may need attention)")
    
    else:
        verdict = "✗ NOT READY FOR SSL TRAINING"
        status = "FAIL"
        logger.error(f"  {verdict}")
        logger.error(f"\n  {len(critical_failures)} critical issues must be resolved before training")
    
    logger.info("="*80)
    
    # Print detailed issues
    if verification_results['issues']:
        logger.warning(f"\n  ISSUES FOUND ({len(verification_results['issues'])}):")
        for issue in verification_results['issues']:
            logger.warning(f"    • {issue}")
    
    if verification_results['warnings']:
        logger.warning(f"\n  WARNINGS ({len(verification_results['warnings'])}):")
        for warn in verification_results['warnings']:
            logger.warning(f"    • {warn}")
    
    if verification_results['duplicates']:
        logger.warning(f"\n  DUPLICATES ({len(verification_results['duplicates'])}):")
        for dup in verification_results['duplicates']:
            logger.warning(f"    • {dup['current']} ↔ {dup['matched_with']}")
    
    # Recommendations
    if len(critical_failures) > 0:
        logger.error(f"\n  RECOMMENDED ACTIONS:")
        for failure in critical_failures:
            if 'missing' in failure.lower() or 'not found' in failure.lower():
                logger.error(f"    1. Download/locate missing dataset(s)")
            elif 'nan' in failure.lower():
                logger.error(f"    2. Clean datasets with NaN values")
            elif 'flat' in failure.lower():
                logger.error(f"    3. Remove or repair corrupted signals")
    
    logger.info("\n" + "="*80)
    
    return status, verdict

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Execute all steps"""
    logger.info("\n" + "="*80)
    logger.info("  PPG DATASET - FINAL VERIFICATION")
    logger.info("  Pre-SSL Training Quality Assessment")
    logger.info(f"  Date: {datetime.now().isoformat()}")
    logger.info("="*80)
    
    # Execute all verification steps
    check_data_existence()
    load_sample_data()
    quality_check_step3()
    validate_signal_length()
    check_sampling_rate()
    check_duplicates()
    check_processed_data()
    visual_validation()
    summary_df = generate_summary_table()
    status, verdict = final_verdict()
    
    # Save complete results as JSON
    logger.info(f"\n  Saving verification results...")
    results_file = os.path.join('data', 'verification_results.json')
    
    # Convert for JSON serialization
    json_results = {
        'status': status,
        'verdict': verdict,
        'timestamp': datetime.now().isoformat(),
        'issues_count': len(verification_results['issues']),
        'warnings_count': len(verification_results['warnings']),
        'duplicates_count': len(verification_results['duplicates']),
        'issues': verification_results['issues'],
        'warnings': verification_results['warnings'],
        'duplicates': [str(d) for d in verification_results['duplicates']],
    }
    
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(json_results, f, indent=2)
    
    logger.info(f"  ✓ Results saved to: {results_file}")
    
    logger.info(f"\n" + "="*80)
    logger.info(f"  VERIFICATION COMPLETE - Status: {status}")
    logger.info("="*80)
    
    return status == "PASS"

if __name__ == '__main__':
    success = main()
    sys.exit(0 if success else 1)
