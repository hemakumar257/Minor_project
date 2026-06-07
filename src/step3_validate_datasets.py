"""
STEP 3: Dataset Validation & Audit
Comprehensive quality check for all datasets before SSL training
"""

import os
import numpy as np
import logging
from pathlib import Path
import matplotlib.pyplot as plt
from scipy import signal as scipy_signal
from scipy.stats import skew, kurtosis
import json
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

DATASETS = {
    'ieee': 'data/raw/ieee',
    'wesad': 'data/raw/WESAD-master',
    'ppg_dalia': 'data/raw/PPG_FieldStudy',
    'vitaldb': 'data/raw/vitaldb',
    'synthetic': 'data/raw/synthetic'
}

AUDIT_OUTPUT = 'data/audit_reports'

def create_audit_dir():
    """Create audit output directory"""
    Path(AUDIT_OUTPUT).mkdir(parents=True, exist_ok=True)
    logger.info(f"✓ Audit directory: {AUDIT_OUTPUT}")

def find_ppg_files(dataset_name, dataset_path):
    """
    Find PPG data files in dataset directory
    Supports: .npy, .npz, .csv, .pkl, .h5, .mat files
    """
    
    ppg_files = []
    
    if not os.path.exists(dataset_path):
        logger.warning(f"  ✗ Path not found: {dataset_path}")
        return ppg_files
    
    try:
        for root, dirs, files in os.walk(dataset_path):
            for file in files:
                if any(file.endswith(ext) for ext in ['.npy', '.npz', '.csv', '.pkl', '.h5', '.mat']):
                    full_path = os.path.join(root, file)
                    ppg_files.append(full_path)
    except Exception as e:
        logger.warning(f"  Error scanning {dataset_path}: {e}")
    
    return ppg_files

def load_ppg_data(file_path):
    """
    Load PPG data from various formats
    Returns: (signals_array, metadata_dict)
    """
    
    signals = None
    metadata = {'file': file_path, 'format': None}
    
    try:
        if file_path.endswith('.npy'):
            signals = np.load(file_path)
            metadata['format'] = 'numpy'
        
        elif file_path.endswith('.npz'):
            data = np.load(file_path)
            # Try common keys
            for key in ['signals', 'data', 'ppg', 'signal']:
                if key in data:
                    signals = data[key]
                    metadata['format'] = 'npz'
                    metadata['key'] = key
                    break
        
        elif file_path.endswith('.csv'):
            signals = np.loadtxt(file_path, delimiter=',')
            metadata['format'] = 'csv'
        
        elif file_path.endswith('.pkl'):
            import pickle
            with open(file_path, 'rb') as f:
                data = pickle.load(f)
                if isinstance(data, np.ndarray):
                    signals = data
                elif isinstance(data, dict):
                    for key in ['signals', 'data', 'ppg', 'signal']:
                        if key in data:
                            signals = data[key]
                            break
            metadata['format'] = 'pickle'
        
        # For .h5 and .mat, require scipy/h5py (optional)
        # Skipping for now to avoid dependency issues
        
        return signals, metadata
    
    except Exception as e:
        logger.debug(f"  Could not load {file_path}: {e}")
        return None, metadata

def validate_ppg_signal(signal, signal_id="unknown"):
    """
    Validate a single PPG signal and return quality metrics
    """
    
    issues = []
    metrics = {
        'signal_id': signal_id,
        'shape': None,
        'data_type': None,
        'has_nan': False,
        'has_inf': False,
        'is_flat': False,
        'n_nans': 0,
        'n_infs': 0,
        'min_val': None,
        'max_val': None,
        'mean_val': None,
        'std_val': None,
        'skewness': None,
        'kurtosis_val': None,
        'sampling_rate_inferred': None,
        'quality_score': 1.0
    }
    
    try:
        # Shape check
        if signal.ndim != 1:
            issues.append(f"Not 1D: shape={signal.shape}")
            return metrics, issues
        
        metrics['shape'] = signal.shape
        metrics['data_type'] = str(signal.dtype)
        
        # NaN check
        nan_count = np.isnan(signal).sum()
        if nan_count > 0:
            issues.append(f"Contains {nan_count} NaN values")
            metrics['has_nan'] = True
            metrics['n_nans'] = int(nan_count)
            metrics['quality_score'] -= 0.3
        
        # Inf check
        inf_count = np.isinf(signal).sum()
        if inf_count > 0:
            issues.append(f"Contains {inf_count} inf values")
            metrics['has_inf'] = True
            metrics['n_infs'] = int(inf_count)
            metrics['quality_score'] -= 0.3
        
        # Remove NaN/Inf for further analysis
        clean_signal = signal[~np.isnan(signal) & ~np.isinf(signal)]
        
        if len(clean_signal) == 0:
            issues.append("All values are NaN or Inf")
            return metrics, issues
        
        # Flat signal check
        signal_std = np.std(clean_signal)
        if signal_std < 1e-6:
            issues.append("Flat signal (std < 1e-6)")
            metrics['is_flat'] = True
            metrics['quality_score'] -= 0.5
        
        # Statistics
        metrics['min_val'] = float(np.min(clean_signal))
        metrics['max_val'] = float(np.max(clean_signal))
        metrics['mean_val'] = float(np.mean(clean_signal))
        metrics['std_val'] = float(signal_std)
        metrics['skewness'] = float(skew(clean_signal))
        metrics['kurtosis_val'] = float(kurtosis(clean_signal))
        
        # Length check
        if len(clean_signal) < 256:
            issues.append(f"Very short signal (length={len(clean_signal)} < 256)")
            metrics['quality_score'] -= 0.2
        
        # Expected PPG range check
        # Typical PPG max amplitude: 50-200
        if metrics['max_val'] < 1:
            issues.append("Very small amplitude (max < 1, might be normalized)")
        elif metrics['max_val'] > 10000:
            issues.append(f"Very large amplitude (max={metrics['max_val']:.0f}, > 10000)")
        
        metrics['quality_score'] = max(0, metrics['quality_score'])
        
    except Exception as e:
        issues.append(f"Error validating: {e}")
        metrics['quality_score'] = 0.0
    
    return metrics, issues

def audit_dataset(dataset_name, dataset_path):
    """
    Comprehensive audit of a single dataset
    """
    
    logger.info(f"\n{'='*70}")
    logger.info(f"Auditing: {dataset_name}")
    logger.info(f"Path: {dataset_path}")
    logger.info(f"{'='*70}")
    
    audit_results = {
        'dataset_name': dataset_name,
        'path': dataset_path,
        'timestamp': datetime.now().isoformat(),
        'files_found': 0,
        'files_scanned': 0,
        'total_signals': 0,
        'valid_signals': 0,
        'files': [],
        'critical_issues': [],
        'warnings': [],
        'statistics': {}
    }
    
    # Find PPG files
    ppg_files = find_ppg_files(dataset_name, dataset_path)
    audit_results['files_found'] = len(ppg_files)
    logger.info(f"Found {len(ppg_files)} potential PPG files")
    
    if len(ppg_files) == 0:
        logger.warning(f"✗ No PPG files found in {dataset_path}")
        audit_results['critical_issues'].append("No PPG files found")
        return audit_results
    
    # Scan each file
    all_metrics = []
    all_issues = []
    
    for file_idx, file_path in enumerate(ppg_files):
        logger.info(f"\n  File {file_idx+1}/{len(ppg_files)}: {os.path.basename(file_path)}")
        
        signals, metadata = load_ppg_data(file_path)
        
        if signals is None:
            logger.warning(f"    ✗ Could not load file")
            audit_results['files'].append({
                'file': file_path,
                'status': 'failed_to_load',
                'signals': 0
            })
            continue
        
        audit_results['files_scanned'] += 1
        
        # Handle 2D arrays (multiple signals)
        if signals.ndim == 2:
            n_signals = signals.shape[0]
            logger.info(f"    ✓ Loaded: {n_signals} signals, shape={signals.shape}")
            
            file_info = {
                'file': file_path,
                'status': 'loaded',
                'format': metadata.get('format'),
                'signals': n_signals,
                'valid_signals': 0,
                'metrics': []
            }
            
            for sig_idx in range(min(n_signals, 100)):  # Audit up to 100 signals per file
                signal = signals[sig_idx]
                metrics, issues = validate_ppg_signal(signal, f"{dataset_name}_{file_idx}_{sig_idx}")
                
                all_metrics.append(metrics)
                all_issues.extend(issues)
                file_info['metrics'].append(metrics)
                
                if len(issues) == 0:
                    file_info['valid_signals'] += 1
                audit_results['total_signals'] += 1
        
        else:
            # Single signal
            logger.info(f"    ✓ Loaded: Single signal, shape={signals.shape}")
            
            metrics, issues = validate_ppg_signal(signals, f"{dataset_name}_{file_idx}")
            all_metrics.append(metrics)
            all_issues.extend(issues)
            
            file_info = {
                'file': file_path,
                'status': 'loaded',
                'format': metadata.get('format'),
                'signals': 1,
                'valid_signals': 1 if len(issues) == 0 else 0,
                'metrics': [metrics]
            }
            audit_results['total_signals'] += 1
        
        audit_results['valid_signals'] += file_info['valid_signals']
        audit_results['files'].append(file_info)
    
    # Summary statistics
    if len(all_metrics) > 0:
        quality_scores = [m['quality_score'] for m in all_metrics]
        audit_results['statistics'] = {
            'mean_quality': float(np.mean(quality_scores)),
            'min_quality': float(np.min(quality_scores)),
            'max_quality': float(np.max(quality_scores)),
            'files_with_issues': sum(1 for f in audit_results['files'] if f.get('valid_signals', 0) < f.get('signals', 0)),
        }
    
    # Critical issues
    n_critical = sum(1 for m in all_metrics if m['quality_score'] < 0.5)
    if n_critical > 0:
        audit_results['critical_issues'].append(f"{n_critical} signals with low quality (score < 0.5)")
    
    logger.info(f"\n  Summary:")
    logger.info(f"    Total signals scanned: {audit_results['total_signals']}")
    logger.info(f"    Valid signals: {audit_results['valid_signals']}")
    logger.info(f"    Mean quality score: {audit_results['statistics'].get('mean_quality', 'N/A')}")
    
    if audit_results['critical_issues']:
        logger.error(f"    Critical issues found:")
        for issue in audit_results['critical_issues']:
            logger.error(f"      - {issue}")
    
    return audit_results

def main():
    """Main execution"""
    
    logger.info("="*70)
    logger.info("STEP 3: Dataset Validation & Audit")
    logger.info("="*70)
    
    create_audit_dir()
    
    all_audit_results = {}
    
    # Audit each dataset
    for dataset_name, dataset_path in DATASETS.items():
        audit_result = audit_dataset(dataset_name, dataset_path)
        all_audit_results[dataset_name] = audit_result
    
    # Save audit report
    report_path = os.path.join(AUDIT_OUTPUT, 'dataset_audit_report.json')
    with open(report_path, 'w') as f:
        json.dump(all_audit_results, f, indent=2, default=str)
    logger.info(f"\n✓ Audit report saved to: {report_path}")
    
    # Generate summary with UTF-8 encoding
    summary_path = os.path.join(AUDIT_OUTPUT, 'audit_summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("="*70 + "\n")
        f.write("DATASET AUDIT SUMMARY\n")
        f.write(f"Generated: {datetime.now().isoformat()}\n")
        f.write("="*70 + "\n\n")
        
        for dataset_name, result in all_audit_results.items():
            f.write(f"\n{dataset_name.upper()}\n{'-'*50}\n")
            f.write(f"  Path: {result['path']}\n")
            f.write(f"  Files found: {result['files_found']}\n")
            f.write(f"  Files scanned: {result['files_scanned']}\n")
            f.write(f"  Total signals: {result['total_signals']}\n")
            f.write(f"  Valid signals: {result['valid_signals']}\n")
            
            if result['statistics']:
                f.write(f"  Mean quality score: {result['statistics'].get('mean_quality', 'N/A'):.3f}\n")
            
            if result['critical_issues']:
                f.write(f"  CRITICAL ISSUES:\n")
                for issue in result['critical_issues']:
                    f.write(f"    - {issue}\n")
            else:
                f.write(f"  Status: ✓ OK\n")
    
    logger.info(f"✓ Summary saved to: {summary_path}")
    
    logger.info("\n✓ Dataset Audit Complete")
    return all_audit_results

if __name__ == '__main__':
    results = main()
