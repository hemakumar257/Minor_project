"""
STEP 4: Dataset Standardization
Resample, segment, normalize, and prepare all datasets for SSL training
"""

import os
import numpy as np
import logging
from pathlib import Path
from scipy.interpolate import interp1d
from scipy import signal as scipy_signal
from datetime import datetime
import json

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

PROCESSED_OUTPUT = 'data/processed'
TARGET_FS = 64  # Target sampling rate (Hz)
WINDOW_SIZE = 512  # 8 seconds @ 64 Hz
WINDOW_OVERLAP = 0.5

def create_processed_dirs():
    """Create directories for processed datasets"""
    datasets = ['ieee', 'wesad', 'ppg_dalia', 'vitaldb', 'synthetic']
    for ds in datasets:
        output_dir = os.path.join(PROCESSED_OUTPUT, ds)
        Path(output_dir).mkdir(parents=True, exist_ok=True)
    logger.info(f"✓ Processed data directories created under {PROCESSED_OUTPUT}")

def resample_signal(signal, fs_orig, fs_target):
    """
    Resample PPG signal from original sampling rate to target rate
    Using linear interpolation for speed
    """
    
    if fs_orig == fs_target:
        return signal
    
    try:
        # Create time vectors
        duration = len(signal) / fs_orig
        t_orig = np.linspace(0, duration, len(signal))
        t_target = np.linspace(0, duration, int(duration * fs_target))
        
        # Interpolation
        f = interp1d(t_orig, signal, kind='linear', bounds_error=False, fill_value='extrapolate')
        resampled = f(t_target)
        
        return resampled
    
    except Exception as e:
        logger.warning(f"Resample failed: {e}")
        return signal

def apply_bandpass_filter(signal, fs, lowcut=0.5, highcut=8.0, order=4):
    """
    Apply bandpass filter to PPG signal
    PPG frequency content typically 0.5-8 Hz (heart rate band)
    """
    
    try:
        nyq = 0.5 * fs
        low = lowcut / nyq
        high = highcut / nyq
        
        if low >= 1 or high >= 1:
            logger.warning(f"Filter freq out of range for fs={fs}Hz")
            return signal
        
        b, a = scipy_signal.butter(order, [low, high], btype='band')
        filtered = scipy_signal.filtfilt(b, a, signal)
        return filtered
    
    except Exception as e:
        logger.warning(f"Filter failed: {e}")
        return signal

def segment_into_windows(signal, window_size=512, overlap=0.5):
    """
    Segment signal into overlapping windows
    overlap=0.5 means 50% overlap between consecutive windows
    """
    
    windows = []
    step = int(window_size * (1 - overlap))
    
    for start in range(0, len(signal) - window_size + 1, step):
        window = signal[start:start + window_size]
        if len(window) == window_size:
            windows.append(window)
    
    return windows

def compute_sqi(window):
    """
    Compute Signal Quality Index (SQI) for a PPG window
    
    Criteria:
    - Skewness: PPG typically has moderate skewness (-1 to 3)
    - Kurtosis: PPG typically has positive kurtosis (1 to 12)
    - Std dev: Should have reasonable variation (> 1e-6)
    """
    
    from scipy.stats import skew, kurtosis
    
    if np.std(window) < 1e-6:
        return False  # Flat signal
    
    s = skew(window)
    k = kurtosis(window)
    
    # PPG-specific thresholds
    if not (-1.0 < s < 3.0):
        return False
    if not (1.0 < k < 12.0):
        return False
    
    return True

def normalize_window(window):
    """
    Z-score normalize PPG window
    """
    
    mean = np.mean(window)
    std = np.std(window) + 1e-8  # Avoid division by zero
    normalized = (window - mean) / std
    
    # Clip extreme values
    normalized = np.clip(normalized, -5, 5)
    
    return normalized

def standardize_signal(signal, fs_orig=None, dataset_name=None):
    """
    Standardize a single PPG signal:
    1. Resample to 64 Hz
    2. Apply bandpass filter
    3. Segment into 512-sample windows
    4. Apply SQI filtering
    5. Normalize each window
    """
    
    processed_windows = []
    issues = []
    
    try:
        # Step 1: Resample
        if fs_orig is not None and fs_orig != TARGET_FS:
            signal = resample_signal(signal, fs_orig, TARGET_FS)
        
        # Step 2: Filter
        signal = apply_bandpass_filter(signal, TARGET_FS)
        
        # Step 3: Segment
        windows = segment_into_windows(signal, WINDOW_SIZE, WINDOW_OVERLAP)
        
        if len(windows) == 0:
            issues.append("Signal too short for windowing")
            return processed_windows, issues
        
        # Step 4 & 5: SQI + Normalize
        for window in windows:
            if compute_sqi(window):
                window = normalize_window(window)
                processed_windows.append(window)
        
        sqi_rejection_rate = 1.0 - (len(processed_windows) / len(windows))
        if sqi_rejection_rate > 0.7:
            issues.append(f"High SQI rejection: {sqi_rejection_rate*100:.0f}%")
    
    except Exception as e:
        issues.append(f"Standardization error: {e}")
    
    return processed_windows, issues

def process_dataset(dataset_name, raw_signals, fs_orig=None):
    """
    Process all signals in a dataset
    
    Returns:
    - List of processed windows
    - Processing statistics
    """
    
    logger.info(f"Processing {dataset_name}...")
    
    all_windows = []
    stats = {
        'input_signals': 0,
        'output_windows': 0,
        'signals_processed': 0,
        'signals_failed': 0,
        'avg_sqi_rejection': 0.0,
        'issues': []
    }
    
    # Handle 1D vs 2D arrays
    if raw_signals.ndim == 1:
        signals_to_process = [raw_signals]
    else:
        signals_to_process = raw_signals
    
    stats['input_signals'] = len(signals_to_process)
    
    # Process each signal
    sqi_rejections = []
    
    for idx, signal in enumerate(signals_to_process):
        try:
            windows, issues = standardize_signal(signal, fs_orig, dataset_name)
            
            if len(windows) > 0:
                all_windows.extend(windows)
                stats['signals_processed'] += 1
                sqi_rejections.append(1.0 - (len(windows) / len(segment_into_windows(signal, WINDOW_SIZE, WINDOW_OVERLAP))))
            else:
                stats['signals_failed'] += 1
                if issues:
                    stats['issues'].append(f"Signal {idx}: {issues[0]}")
        
        except Exception as e:
            stats['signals_failed'] += 1
            stats['issues'].append(f"Signal {idx}: {str(e)}")
        
        # Progress
        if (idx + 1) % max(1, len(signals_to_process) // 10) == 0:
            logger.info(f"  {idx+1}/{len(signals_to_process)} signals processed")
    
    stats['output_windows'] = len(all_windows)
    if sqi_rejections:
        stats['avg_sqi_rejection'] = np.mean(sqi_rejections)
    
    if len(all_windows) > 0:
        all_windows = np.array(all_windows)
        logger.info(f"  ✓ {stats['output_windows']} windows generated from {stats['signals_processed']} signals")
        logger.info(f"  SQI rejection rate: {stats['avg_sqi_rejection']*100:.1f}%")
    
    return all_windows, stats

def save_processed_dataset(dataset_name, windows, stats):
    """
    Save processed dataset to standardized format
    """
    
    if windows is None or len(windows) == 0:
        logger.warning(f"No windows to save for {dataset_name}")
        return False
    
    try:
        output_dir = os.path.join(PROCESSED_OUTPUT, dataset_name)
        
        # Save as .npy (efficient format)
        data_path = os.path.join(output_dir, f'{dataset_name}_processed.npy')
        np.save(data_path, windows)
        logger.info(f"  ✓ Saved: {data_path} ({windows.nbytes/1024/1024:.1f} MB)")
        
        # Save metadata
        metadata = {
            'dataset_name': dataset_name,
            'timestamp': datetime.now().isoformat(),
            'n_windows': len(windows),
            'window_size': WINDOW_SIZE,
            'sampling_rate': TARGET_FS,
            'duration_per_window': WINDOW_SIZE / TARGET_FS,
            'preprocessing': {
                'resampling': f'to {TARGET_FS} Hz',
                'filtering': 'bandpass (0.5-8 Hz)',
                'windowing': f'{WINDOW_SIZE} samples, {WINDOW_OVERLAP*100:.0f}% overlap',
                'sqi_filtering': 'enabled',
                'normalization': 'z-score'
            },
            'statistics': {
                'input_signals': stats['input_signals'],
                'signals_successfully_processed': stats['signals_processed'],
                'signals_failed': stats['signals_failed'],
                'avg_sqi_rejection_rate': float(stats['avg_sqi_rejection']),
                'output_windows': stats['output_windows']
            }
        }
        
        metadata_path = os.path.join(output_dir, f'{dataset_name}_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"  ✓ Saved: {metadata_path}")
        
        return True
    
    except Exception as e:
        logger.error(f"Error saving {dataset_name}: {e}")
        return False

def main():
    """Main execution"""
    
    logger.info("="*70)
    logger.info("STEP 4: Dataset Standardization")
    logger.info("="*70)
    
    create_processed_dirs()
    
    # Process each dataset
    overall_stats = {}
    
    # 1. Synthetic (if exists)
    try:
        synthetic_path = 'data/raw/synthetic/synthetic_ppg.npy'
        if os.path.exists(synthetic_path):
            logger.info(f"\nProcessing synthetic dataset...")
            synthetic_data = np.load(synthetic_path)
            windows, stats = process_dataset('synthetic', synthetic_data, fs_orig=64)
            save_processed_dataset('synthetic', windows, stats)
            overall_stats['synthetic'] = stats
    except Exception as e:
        logger.warning(f"Could not process synthetic: {e}")
    
    logger.info("\n✓ Dataset Standardization Complete")
    logger.info(f"Processed datasets saved to: {PROCESSED_OUTPUT}")
    
    return overall_stats

if __name__ == '__main__':
    stats = main()
