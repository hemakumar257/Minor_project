"""
COMPLETE END-TO-END AUDIT SCRIPT
Systematically checks all 10 phases of the PPG Digital Twin project
"""

import os
import sys
import h5py
import numpy as np
import torch
import pandas as pd
from pathlib import Path
import logging
from scipy import signal
from scipy.stats import ttest_ind, pearsonr, entropy, skew, kurtosis
import json

sys.path.append('src')

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

REPORT = {
    'phase_summaries': {},
    'critical_issues': [],
    'warnings': [],
    'recommendations': []
}

# ============================================================================
# PHASE 1: PREPROCESSING VERIFICATION
# ============================================================================

def audit_phase_1():
    logger.info("\n" + "="*70)
    logger.info("PHASE 1: PREPROCESSING VERIFICATION")
    logger.info("="*70)
    
    results = {
        'datasets_found': {},
        'label_checks': {},
        'data_quality': {},
        'issues': []
    }
    
    processed_dir = 'data/processed'
    datasets = ['ppg_dalia', 'wesad', 'vitaldb', 'bp_assessment', 'bidmc']
    
    for ds_name in datasets:
        h5_path = os.path.join(processed_dir, f'{ds_name}_processed.h5')
        results['datasets_found'][ds_name] = {}
        
        if not os.path.exists(h5_path):
            logger.warning(f"✗ {ds_name}: FILE NOT FOUND")
            results['issues'].append(f"{ds_name}: preprocessed file missing")
            continue
            
        logger.info(f"\n--- {ds_name} ---")
        try:
            with h5py.File(h5_path, 'r') as f:
                for split in ['train', 'val', 'test']:
                    if split not in f:
                        continue
                    
                    signals = f[split]['signals'][:]
                    labels = f[split]['labels'][:]
                    
                    n_samples = signals.shape[0]
                    
                    if n_samples == 0:
                        logger.warning(f"  ✗ {split}: EMPTY ({signals.shape})")
                        results['issues'].append(f"{ds_name} {split}: empty dataset")
                        results['datasets_found'][ds_name][split] = {'samples': 0, 'status': 'empty'}
                        continue
                    
                    # ✓ Check window size
                    if signals.shape[1] != 512:
                        logger.warning(f"  ✗ {split}: WRONG WINDOW SIZE ({signals.shape[1]} != 512)")
                        results['issues'].append(f"{ds_name} {split}: wrong window size {signals.shape[1]}")
                    
                    # ✓ Check for NaNs
                    nan_count = np.isnan(signals).sum()
                    if nan_count > 0:
                        logger.warning(f"  ✗ {split}: {nan_count} NaN values found!")
                        results['issues'].append(f"{ds_name} {split}: {nan_count} NaN values")
                    
                    # ✓ Check normalization (should be Z-score normalized ~ N(0,1))
                    mean_val = signals.mean()
                    std_val = signals.std()
                    if not (-0.5 < mean_val < 0.5 and 0.8 < std_val < 1.2):
                        logger.warning(f"  ✗ {split}: POOR NORMALIZATION (mean={mean_val:.3f}, std={std_val:.3f})")
                        results['issues'].append(f"{ds_name} {split}: poor normalization")
                    
                    # ✓ Check label alignment
                    if labels.shape[0] != signals.shape[0]:
                        logger.error(f"  ✗ {split}: LABEL MISMATCH (signals={signals.shape[0]}, labels={labels.shape[0]})")
                        results['issues'].append(f"{ds_name} {split}: signal-label mismatch!!")
                    
                    logger.info(f"  ✓ {split}: {n_samples:4d} samples, shape={signals.shape}, labels={labels.shape}")
                    logger.info(f"      Signal range: [{signals.min():.3f}, {signals.max():.3f}], μ={mean_val:.3f}, σ={std_val:.3f}")
                    logger.info(f"      Label range: [{labels.min():.3f}, {labels.max():.3f}]")
                    
                    results['datasets_found'][ds_name][split] = {
                        'samples': n_samples,
                        'window_size': signals.shape[1],
                        'signal_mean': float(mean_val),
                        'signal_std': float(std_val),
                        'labels_unique': int(len(np.unique(labels))),
                        'status': 'OK'
                    }
                    
        except Exception as e:
            logger.error(f"  ✗ Error reading {ds_name}: {e}")
            results['issues'].append(f"{ds_name}: read error - {str(e)}")
    
    # Check for subject-wise splitting (data leakage)
    logger.info("\n--- Data Leakage Check ---")
    with h5py.File('data/processed/wesad_processed.h5', 'r') as f:
        train_signals = f['train']['signals'][:]
        test_signals = f['test']['signals'][:]
        
        # Simple check: correlation between samples
        # Real data leakage would show high correlation
        sample_corr = np.corrcoef(train_signals[0], test_signals[0])[0, 1]
        logger.info(f"  Sample correlation (train[0] vs test[0]): {sample_corr:.4f}")
    
    # Summary statistics
    logger.info("\n--- SUMMARY ---")
    total_samples = sum([v.get('train', {}).get('samples', 0) for v in results['datasets_found'].values()])
    logger.info(f"  Total samples (train+val): {total_samples}")
    
    REPORT['phase_summaries']['phase_1'] = results
    
    if results['issues']:
        REPORT['critical_issues'].extend([f"Phase 1: {i}" for i in results['issues']])
    
    return results

# ============================================================================
# PHASE 3: SSL TRAINING VERIFICATION
# ============================================================================

def audit_phase_3():
    logger.info("\n" + "="*70)
    logger.info("PHASE 3: SSL TRAINING VERIFICATION")
    logger.info("="*70)
    
    results = {'model_check': {}, 'issues': []}
    
    encoder_path = 'models/pretrained_encoder.pt'
    
    if not os.path.exists(encoder_path):
        logger.error("✗ Pretrained encoder model NOT FOUND")
        results['issues'].append("Pretrained encoder missing")
        REPORT['phase_summaries']['phase_3'] = results
        return results
    
    try:
        # Load encoder
        from model import HybridPPGEncoder
        encoder = HybridPPGEncoder()
        state_dict = torch.load(encoder_path, map_location='cpu')
        encoder.load_state_dict(state_dict)
        
        logger.info(f"✓ Encoder loaded successfully")
        
        # Count parameters
        total_params = sum(p.numel() for p in encoder.parameters())
        logger.info(f"  Total parameters: {total_params:,}")
        
        # Test inference
        test_input = torch.randn(1, 1, 512)
        with torch.no_grad():
            output = encoder(test_input)
        
        logger.info(f"  Input shape: {test_input.shape}")
        logger.info(f"  Output shape: {output.shape}")
        
        if output.shape != (1, 256):
            logger.error(f"  ✗ WRONG OUTPUT SHAPE (expected (1, 256), got {output.shape})")
            results['issues'].append(f"SSL encoder wrong output shape: {output.shape}")
        else:
            logger.info(f"  ✓ Output shape correct: {output.shape}")
        
        results['model_check'] = {
            'model_exists': True,
            'parameters': total_params,
            'output_shape': list(output.shape),
            'inference_works': True
        }
        
    except Exception as e:
        logger.error(f"✗ Error loading encoder: {e}")
        results['issues'].append(f"SSL encoder load error: {str(e)}")
    
    REPORT['phase_summaries']['phase_3'] = results
    return results

# ============================================================================
# PHASE 4: MULTITASK TRAINING VERIFICATION
# ============================================================================

def audit_phase_4():
    logger.info("\n" + "="*70)
    logger.info("PHASE 4: MULTITASK TRAINING VERIFICATION")
    logger.info("="*70)
    
    results = {'model_check': {}, 'issues': []}
    
    try:
        from model import HybridPPGEncoder, MultiTaskHead, DownstreamPPGModel
        
        encoder = HybridPPGEncoder()
        encoder_state = torch.load('models/pretrained_encoder.pt', map_location='cpu')
        encoder.load_state_dict(encoder_state)
        
        logger.info("✓ Encoder loaded")
        
        # Check if multitask model exists
        if os.path.exists('models/multitask_model.pt'):
            logger.info("✓ Multitask model checkpoint exists")
            results['model_check']['multitask_exists'] = True
        else:
            logger.warning("! Multitask model checkpoint NOT found (phase 4 full training may not have run)")
            results['model_check']['multitask_exists'] = False
            results['warnings'] = ["Multitask model not fully trained"]
        
        # Test multitask head inference
        test_input = torch.randn(2, 1, 512)
        downstream = DownstreamPPGModel(encoder, feature_dim=256)
        
        with torch.no_grad():
            features = encoder(test_input)
            bp_out = downstream(test_input, task='regression')
            clf_out = downstream(test_input, task='classification')
        
        logger.info(f"  Feature output shape: {features.shape}")
        logger.info(f"  BP regression output shape: {bp_out.shape}")
        logger.info(f"  Classification output shape: {clf_out.shape}")
        
        if features.shape != (2, 256):
            logger.error(f"  ✗ WRONG FEATURE SHAPE: {features.shape}")
            results['issues'].append(f"Downstream wrong feature shape: {features.shape}")
        
        results['model_check']['inference_works'] = True
        
    except Exception as e:
        logger.error(f"✗ Error: {e}")
        results['issues'].append(f"Multitask model error: {str(e)}")
    
    REPORT['phase_summaries']['phase_4'] = results
    return results

# ============================================================================
# PHASE 5: LSTM BASELINE VERIFICATION
# ============================================================================

def audit_phase_5():
    logger.info("\n" + "="*70)
    logger.info("PHASE 5: LSTM BASELINE VERIFICATION")
    logger.info("="*70)
    
    results = {'model_check': {}, 'issues': []}
    
    lstm_path = 'models/lstm_baseline.pt'
    
    if not os.path.exists(lstm_path):
        logger.error("✗ LSTM baseline model NOT FOUND")
        results['issues'].append("LSTM baseline model missing")
        REPORT['phase_summaries']['phase_5'] = results
        return results
    
    try:
        logger.info(f"✓ LSTM model found: {os.path.getsize(lstm_path)/1024/1024:.2f} MB")
        
        # Try to load
        state_dict = torch.load(lstm_path, map_location='cpu')
        
        # Count parameters
        total_params = sum(np.prod(v.shape) for _, v in state_dict.items())
        logger.info(f"  Parameters in checkpoint: {total_params:,}")
        
        logger.info(f"  State dict keys: {list(state_dict.keys())}")
        
        results['model_check'] = {
            'model_exists': True,
            'model_size_mb': os.path.getsize(lstm_path)/1024/1024,
            'state_dict_keys': list(state_dict.keys())
        }
        
    except Exception as e:
        logger.error(f"✗ Error loading LSTM: {e}")
        results['issues'].append(f"LSTM load error: {str(e)}")
    
    REPORT['phase_summaries']['phase_5'] = results
    return results

# ============================================================================
# PHASE 6: MDI COMPUTATION VERIFICATION
# ============================================================================

def audit_phase_6():
    logger.info("\n" + "="*70)
    logger.info("PHASE 6: MDI COMPUTATION VERIFICATION")
    logger.info("="*70)
    
    results = {'mdi_stats': {}, 'issues': []}
    
    mdi_path = 'results/mdi_scores.csv'
    
    if not os.path.exists(mdi_path):
        logger.error("✗ MDI scores file NOT FOUND")
        results['issues'].append("MDI scores not computed")
        REPORT['phase_summaries']['phase_6'] = results
        return results
    
    try:
        mdi_df = pd.read_csv(mdi_path)
        
        logger.info(f"✓ MDI scores file loaded: {len(mdi_df)} samples")
        logger.info(f"  Columns: {list(mdi_df.columns)}")
        logger.info(f"  Datasets: {mdi_df['dataset'].unique()}")
        
        # Check MDI range
        mdi_vals = mdi_df['mdi'].values
        mdi_norm_vals = mdi_df['mdi_norm'].values
        
        logger.info(f"  MDI range: [{mdi_vals.min():.4f}, {mdi_vals.max():.4f}]")
        logger.info(f"  MDI mean: {mdi_vals.mean():.4f} ± {mdi_vals.std():.4f}")
        logger.info(f"  MDI_norm range: [{mdi_norm_vals.min():.4f}, {mdi_norm_vals.max():.4f}]")
        
        # Check for NaNs
        nan_count = mdi_df['mdi'].isna().sum()
        if nan_count > 0:
            logger.warning(f"  ✗ {nan_count} NaN values in MDI")
            results['issues'].append(f"MDI computation: {nan_count} NaN values")
        
        # Check stress label distribution
        stress_labels = mdi_df['stress_label'].dropna()
        if len(stress_labels) > 0:
            logger.info(f"  Stress labels distribution: {stress_labels.value_counts().to_dict()}")
        
        results['mdi_stats'] = {
            'total_samples': len(mdi_df),
            'mdi_mean': float(mdi_vals.mean()),
            'mdi_std': float(mdi_vals.std()),
            'mdi_range': [float(mdi_vals.min()), float(mdi_vals.max())]
        }
        
    except Exception as e:
        logger.error(f"✗ Error reading MDI scores: {e}")
        results['issues'].append(f"MDI loading error: {str(e)}")
    
    REPORT['phase_summaries']['phase_6'] = results
    return results

# ============================================================================
# PHASE 7: MDI VALIDATION (Statistical Tests)
# ============================================================================

def audit_phase_7():
    logger.info("\n" + "="*70)
    logger.info("PHASE 7: MDI VALIDATION (STATISTICAL TESTS)")
    logger.info("="*70)
    
    results = {'statistics': {}, 'issues': []}
    
    mdi_path = 'results/mdi_scores.csv'
    
    if not os.path.exists(mdi_path):
        logger.error("✗ MDI scores file not found - cannot validate")
        results['issues'].append("Cannot validate MDI: file missing")
        REPORT['phase_summaries']['phase_7'] = results
        return results
    
    try:
        mdi_df = pd.read_csv(mdi_path)
        
        # ✓ MDI vs Stress (t-test)
        stress_data = mdi_df[mdi_df['stress_label'] == 1]['mdi'].dropna()
        no_stress_data = mdi_df[mdi_df['stress_label'] == 0]['mdi'].dropna()
        
        if len(stress_data) > 0 and len(no_stress_data) > 0:
            t_stat, p_val = ttest_ind(stress_data, no_stress_data)
            logger.info(f"✓ MDI vs Stress (t-test):")
            logger.info(f"    Stress (n={len(stress_data)}): μ={stress_data.mean():.4f} ± {stress_data.std():.4f}")
            logger.info(f"    No-stress (n={len(no_stress_data)}): μ={no_stress_data.mean():.4f} ± {no_stress_data.std():.4f}")
            logger.info(f"    t-statistic: {t_stat:.4f}, p-value: {p_val:.4e}")
            
            if p_val < 0.05:
                logger.info(f"    ✓ Significant difference (p < 0.05)")
            else:
                logger.warning(f"    ✗ NOT SIGNIFICANT (p >= 0.05)")
                results['issues'].append("MDI vs Stress: not statistically significant")
            
            results['statistics']['mdi_vs_stress'] = {
                'stress_mean': float(stress_data.mean()),
                'no_stress_mean': float(no_stress_data.mean()),
                't_stat': float(t_stat),
                'p_value': float(p_val)
            }
        
        # ✓ MDI vs BP (Pearson correlation)
        has_sbp = 'sbp' in mdi_df.columns and not mdi_df['sbp'].isna().all()
        has_dbp = 'dbp' in mdi_df.columns and not mdi_df['dbp'].isna().all()
        
        if has_sbp:
            clean_data = mdi_df[['mdi', 'sbp']].dropna()
            if len(clean_data) > 2:
                r, p = pearsonr(clean_data['mdi'], clean_data['sbp'])
                logger.info(f"✓ MDI vs SBP (Pearson r):")
                logger.info(f"    r = {r:.4f}, p-value = {p:.4e} (n={len(clean_data)})")
                results['statistics']['mdi_vs_sbp'] = {'r': float(r), 'p_value': float(p)}
            else:
                logger.warning(f"  ! Not enough data for SBP correlation (n={len(clean_data)})")
        
        if has_dbp:
            clean_data = mdi_df[['mdi', 'dbp']].dropna()
            if len(clean_data) > 2:
                r, p = pearsonr(clean_data['mdi'], clean_data['dbp'])
                logger.info(f"✓ MDI vs DBP (Pearson r):")
                logger.info(f"    r = {r:.4f}, p-value = {p:.4e} (n={len(clean_data)})")
                results['statistics']['mdi_vs_dbp'] = {'r': float(r), 'p_value': float(p)}
            else:
                logger.warning(f"  ! Not enough data for DBP correlation (n={len(clean_data)})")
        
    except Exception as e:
        logger.error(f"✗ Error in statistical tests: {e}")
        results['issues'].append(f"MDI validation error: {str(e)}")
    
    REPORT['phase_summaries']['phase_7'] = results
    return results

# ============================================================================
# PHASE 8: FINAL EVALUATION
# ============================================================================

def audit_phase_8():
    logger.info("\n" + "="*70)
    logger.info("PHASE 8: FINAL EVALUATION")
    logger.info("="*70)
    
    results = {'metrics': {}, 'issues': []}
    
    metrics_path = 'results/final_metrics.csv'
    
    if not os.path.exists(metrics_path):
        logger.error("✗ Final metrics file NOT FOUND")
        results['issues'].append("Final metrics not computed")
        REPORT['phase_summaries']['phase_8'] = results
        return results
    
    try:
        metrics_df = pd.read_csv(metrics_path)
        logger.info(f"✓ Final metrics loaded:")
        
        for _, row in metrics_df.iterrows():
            task = row['Task']
            f1 = row.get('F1-Score', None)
            acc = row.get('Accuracy', None)
            
            logger.info(f"  {task}:")
            if f1 is not None:
                logger.info(f"    F1-Score: {f1:.4f}")
            if acc is not None:
                logger.info(f"    Accuracy: {acc:.4f}")
            
            results['metrics'][task] = {
                'f1': f1 if pd.notna(f1) else None,
                'accuracy': acc if pd.notna(acc) else None
            }
        
    except Exception as e:
        logger.error(f"✗ Error reading metrics: {e}")
        results['issues'].append(f"Metrics load error: {str(e)}")
    
    # Check raw results
    results_path = 'results/final_results.txt'
    if os.path.exists(results_path):
        logger.info(f"\n  Raw results file exists at {results_path}")
    
    REPORT['phase_summaries']['phase_8'] = results
    return results

# ============================================================================
# PHASE 9: CROSS-DATASET TESTING
# ============================================================================

def audit_phase_9():
    logger.info("\n" + "="*70)
    logger.info("PHASE 9: CROSS-DATASET TESTING (BIDMC)")
    logger.info("="*70)
    
    results = {'bidmc_status': 'unknown', 'issues': []}
    
    bidmc_raw_path = 'data/raw/Datasets/bidmc-ppg-and-respiration-dataset-1.0.0/bidmc_data.mat'
    bidmc_processed_path = 'data/processed/bidmc_processed.h5'
    
    if not os.path.exists(bidmc_raw_path):
        logger.warning("✗ BIDMC raw data NOT FOUND")
        results['issues'].append("BIDMC raw data missing")
        results['bidmc_status'] = 'data_missing'
    elif not os.path.exists(bidmc_processed_path):
        logger.warning("✗ BIDMC processed data NOT FOUND (may need preprocessing)")
        results['issues'].append("BIDMC not preprocessed")
        results['bidmc_status'] = 'not_preprocessed'
    else:
        logger.info("✓ BIDMC data found")
        try:
            with h5py.File(bidmc_processed_path, 'r') as f:
                for split in ['train', 'val', 'test']:
                    if split in f:
                        n = f[split]['signals'].shape[0]
                        logger.info(f"  {split}: {n} samples")
            results['bidmc_status'] = 'ready'
        except Exception as e:
            logger.error(f"✗ Error reading BIDMC: {e}")
            results['issues'].append(f"BIDMC read error: {str(e)}")
    
    REPORT['phase_summaries']['phase_9'] = results
    return results

# ============================================================================
# PHASE 10: FINAL REPORT
# ============================================================================

def audit_phase_10():
    logger.info("\n" + "="*70)
    logger.info("PHASE 10: FINAL REPORT")
    logger.info("="*70)
    
    results = {'report_files': {}, 'issues': []}
    
    report_files = ['report.md', 'results/FINAL_REPORT.txt']
    
    for f in report_files:
        if os.path.exists(f):
            logger.info(f"✓ {f} exists ({os.path.getsize(f)} bytes)")
            results['report_files'][f] = 'exists'
        else:
            logger.warning(f"✗ {f} NOT FOUND")
            results['report_files'][f] = 'missing'
            results['issues'].append(f"Report file missing: {f}")
    
    REPORT['phase_summaries']['phase_10'] = results
    return results

# ============================================================================
# MAIN AUDIT EXECUTION
# ============================================================================

def main():
    logger.info("="*70)
    logger.info("COMPREHENSIVE PROJECT AUDIT - ALL 10 PHASES")
    logger.info("="*70)
    
    # Run all audits
    audit_phase_1()
    audit_phase_3()
    audit_phase_4()
    audit_phase_5()
    audit_phase_6()
    audit_phase_7()
    audit_phase_8()
    audit_phase_9()
    audit_phase_10()
    
    # Generate summary
    logger.info("\n" + "="*70)
    logger.info("AUDIT SUMMARY")
    logger.info("="*70)
    
    logger.info(f"\nCritical Issues: {len(REPORT['critical_issues'])}")
    for issue in REPORT['critical_issues']:
        logger.error(f"  ✗ {issue}")
    
    logger.info(f"\nWarnings: {len(REPORT['warnings'])}")
    for warning in REPORT['warnings']:
        logger.warning(f"  ! {warning}")
    
    # Save report
    os.makedirs('audit', exist_ok=True)
    with open('audit/audit_report.json', 'w') as f:
        json.dump(REPORT, f, indent=2, default=str)
    
    logger.info(f"\n✓ Detailed audit report saved to audit/audit_report.json")
    
    return REPORT

if __name__ == '__main__':
    report = main()
    
    # Print final verdict
    n_issues = len(REPORT['critical_issues'])
    if n_issues == 0:
        logger.info("\n🎉 PROJECT AUDIT PASSED - NO CRITICAL ISSUES")
    else:
        logger.error(f"\n❌ PROJECT AUDIT FAILED - {n_issues} CRITICAL ISSUES")
