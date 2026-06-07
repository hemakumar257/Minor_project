"""
STEP 2: Generate Synthetic PPG Dataset
Generate 10,000+ synthetic PPG signals with realistic variations
Using NeuroKit2 for physiologically accurate signals
"""

import os
import numpy as np
import logging
from pathlib import Path
from datetime import datetime
from scipy import signal as scipy_signal
from scipy.ndimage import gaussian_filter1d

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = "data/raw/synthetic"

# Try to import neurokit2 (optional, will use fallback if unavailable)
try:
    import neurokit2 as nk
    HAS_NEUROKIT = True
    logger.info("✓ NeuroKit2 available - using realistic PPG generation")
except ImportError:
    HAS_NEUROKIT = False
    logger.warning("⚠️  NeuroKit2 not available - using synthetic waveform generator")

def create_output_dir():
    """Create output directory"""
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    logger.info(f"✓ Output directory: {OUTPUT_DIR}")

def generate_ppg_neurokit(n_samples=512, sampling_rate=64, heart_rate=None):
    """
    Generate realistic PPG signal using NeuroKit2
    PPG = heart rate response captured by photoplethysmography
    """
    
    if heart_rate is None:
        heart_rate = np.random.randint(50, 140)
    
    try:
        # Generate PPG signal from heart rate
        ppg = nk.ppg_simulate(
            duration=n_samples/sampling_rate,
            sampling_rate=sampling_rate,
            heart_rate=heart_rate,
            method='ChaosDynamicsModel'
        )
        return ppg, heart_rate
    except Exception as e:
        logger.debug(f"NeuroKit2 generation failed: {e}")
        return None, None

def generate_ppg_synthetic(n_samples=512, sampling_rate=64, heart_rate=None):
    """
    Generate synthetic PPG signal using mathematical model
    
    PPG = DC component + AC component (heart rate) + Noise
    
    Components:
    - DC: Baseline optical absorption (slow changes, e.g., movement)
    - AC: Heart rate pulsations (typically 0.5-3 Hz)
    - High-frequency: Respiration (~0.3 Hz), noise
    """
    
    if heart_rate is None:
        heart_rate = np.random.randint(50, 140)
    
    t = np.arange(n_samples) / sampling_rate  # Time vector (8 seconds for n_samples=512, fs=64)
    
    # 1. DC component (slow baseline drift)
    dc_offset = 100.0 + np.random.randn() * 10
    dc_trend = scipy_signal.detrend(np.cumsum(np.random.randn(n_samples) * 0.1))
    dc = dc_offset + dc_trend
    
    # 2. AC component (heart rate modulation)
    heart_rate_hz = heart_rate / 60.0  # Convert BPM to Hz
    ac_amplitude = 20 + np.random.randn() * 5  # Variable amplitude
    
    # Create heart rate signal with some variation
    ppg_hr = ac_amplitude * np.sin(2 * np.pi * heart_rate_hz * t)
    
    # Add dicrotic notch (characteristic PPG feature)
    dicrotic_strength = np.random.uniform(0.2, 0.5)
    dicrotic_notch = dicrotic_strength * ac_amplitude * np.sin(2 * np.pi * heart_rate_hz * t * 2 + np.pi)
    ppg_hr += dicrotic_notch * 0.3
    
    # 3. Respiration component (~0.3 Hz)
    respiration_rate = np.random.uniform(0.15, 0.4)  # Hz
    ppg_respiration = 10 * np.sin(2 * np.pi * respiration_rate * t)
    
    # 4. Combine components
    ppg = dc + ppg_hr + ppg_respiration
    
    return ppg, heart_rate

def add_motion_artifact(signal, artifact_type='gauss'):
    """
    Add realistic motion artifacts to PPG signal
    
    Types:
    - gauss: Gaussian noise bursts (sensor noise)
    - linear: Linear baseline drift (body motion)
    - spike: Sudden amplitude changes
    """
    
    signal = signal.copy()
    n = len(signal)
    
    if artifact_type == 'gauss':
        # Random Gaussian noise bursts
        n_bursts = np.random.randint(0, 3)
        for _ in range(n_bursts):
            burst_start = np.random.randint(0, n-50)
            burst_len = np.random.randint(10, 50)
            burst_amp = np.random.uniform(5, 20)
            signal[burst_start:burst_start+burst_len] += np.random.randn(burst_len) * burst_amp
    
    elif artifact_type == 'linear':
        # Baseline drift (linear segment)
        n_drifts = np.random.randint(0, 2)
        for _ in range(n_drifts):
            drift_start = np.random.randint(0, n-100)
            drift_len = np.random.randint(50, 150)
            drift_mag = np.random.uniform(-20, 20)
            drift = np.linspace(0, drift_mag, drift_len)
            end_idx = min(drift_start + drift_len, n)
            signal[drift_start:end_idx] += drift[:end_idx-drift_start]
    
    elif artifact_type == 'spike':
        # Sudden amplitude changes
        n_spikes = np.random.randint(0, 2)
        for _ in range(n_spikes):
            spike_pos = np.random.randint(0, n)
            spike_amp = np.random.uniform(-30, 30)
            spike_width = np.random.randint(1, 5)
            signal[spike_pos:spike_pos+spike_width] += spike_amp
    
    return signal

def normalize_ppg(signal):
    """
    Normalize PPG signal to have zero mean and unit variance
    Standard feature scaling for ML models
    """
    signal = (signal - np.mean(signal)) / (np.std(signal) + 1e-8)
    # Clip to reasonable range to handle outliers
    signal = np.clip(signal, -5, 5)
    return signal

def generate_synthetic_dataset(n_signals=10000, n_samples=512, sampling_rate=64):
    """
    Generate large synthetic PPG dataset
    
    Features varied to simulate real-world diversity:
    - Heart rate: 50-140 BPM
    - Amplitude: variable
    - Noise: 3 types of motion artifacts
    - Signal quality: varies
    """
    
    logger.info(f"Generating {n_signals} synthetic PPG signals...")
    logger.info(f"  Signal length: {n_samples} samples (~{n_samples/sampling_rate:.1f} sec @ {sampling_rate} Hz)")
    
    signals = []
    metadata = {
        'heart_rates': [],
        'signal_types': [],
        'artifact_types': [],
        'quality_scores': []
    }
    
    # Progress indicator
    checkpoint_interval = max(1, n_signals // 10)
    
    for idx in range(n_signals):
        try:
            # Use NeuroKit2 if available (more realistic), fallback to synthetic
            if HAS_NEUROKIT and np.random.rand() > 0.3:
                ppg, hr = generate_ppg_neurokit(n_samples, sampling_rate)
                signal_type = 'neurokit'
                if ppg is None:
                    ppg, hr = generate_ppg_synthetic(n_samples, sampling_rate)
                    signal_type = 'synthetic'
            else:
                ppg, hr = generate_ppg_synthetic(n_samples, sampling_rate)
                signal_type = 'synthetic'
            
            # Add motion artifacts (70% of signals have some artifact)
            artifact_type = None
            if np.random.rand() > 0.3:
                artifact_type = np.random.choice(['gauss', 'linear', 'spike'])
                ppg = add_motion_artifact(ppg, artifact_type)
            
            # Normalize
            ppg = normalize_ppg(ppg)
            
            # Estimate signal quality (simple metric)
            has_nan = np.isnan(ppg).any()
            has_inf = np.isinf(ppg).any()
            is_flat = np.std(ppg) < 0.01
            
            if not (has_nan or has_inf or is_flat):
                signals.append(ppg)
                metadata['heart_rates'].append(hr)
                metadata['signal_types'].append(signal_type)
                metadata['artifact_types'].append(artifact_type if artifact_type else 'none')
                metadata['quality_scores'].append(1.0 if artifact_type is None else 0.7)
            
            # Progress
            if (idx + 1) % checkpoint_interval == 0:
                logger.info(f"  Generated {idx + 1}/{n_signals} signals...")
        
        except Exception as e:
            logger.debug(f"Failed to generate signal {idx}: {e}")
            continue
    
    if len(signals) > 0:
        signals = np.array(signals)
        logger.info(f"✓ Generated {len(signals)} valid signals")
        return signals, metadata
    else:
        logger.error("Failed to generate any valid signals")
        return None, None

def save_synthetic_dataset(signals, metadata):
    """Save synthetic dataset and metadata"""
    
    if signals is None:
        logger.error("No signals to save")
        return False
    
    try:
        # Save signals
        output_path = os.path.join(OUTPUT_DIR, "synthetic_ppg.npy")
        np.save(output_path, signals)
        logger.info(f"✓ Saved synthetic signals to: {output_path}")
        logger.info(f"  Shape: {signals.shape}")
        logger.info(f"  Memory: {signals.nbytes / 1024 / 1024:.1f} MB")
        
        # Save metadata
        metadata_path = os.path.join(OUTPUT_DIR, "synthetic_metadata.txt")
        with open(metadata_path, 'w') as f:
            f.write(f"Synthetic PPG Dataset Metadata\n")
            f.write(f"Generated: {datetime.now().isoformat()}\n")
            f.write(f"Total Signals: {len(signals)}\n")
            f.write(f"Signal Length: {signals.shape[1]} samples\n")
            f.write(f"Sampling Rate: 64 Hz\n")
            f.write(f"Duration per Signal: {signals.shape[1]/64:.1f} seconds\n")
            f.write(f"\nStatistics:\n")
            f.write(f"  Mean HR: {np.mean(metadata['heart_rates']):.1f} BPM\n")
            f.write(f"  Std HR: {np.std(metadata['heart_rates']):.1f} BPM\n")
            neurokit_count = sum(1 for t in metadata['signal_types'] if t=='neurokit')
            synthetic_count = sum(1 for t in metadata['signal_types'] if t=='synthetic')
            f.write(f"  Signal Type Distribution: NeuroKit2={neurokit_count}, Synthetic={synthetic_count}\n")
            artifact_types = set(metadata['artifact_types'])
            artifacts_str = ', '.join([f"{a}={metadata['artifact_types'].count(a)}" for a in artifact_types])
            f.write(f"  Artifact Types: {artifacts_str}\n")
            f.write(f"  Mean Quality Score: {np.mean(metadata['quality_scores']):.3f}\n")
        
        logger.info(f"✓ Saved metadata to: {metadata_path}")
        
        # Save detailed metadata as numpy
        np.savez(
            os.path.join(OUTPUT_DIR, "synthetic_metadata.npz"),
            heart_rates=metadata['heart_rates'],
            signal_types=metadata['signal_types'],
            artifact_types=metadata['artifact_types'],
            quality_scores=metadata['quality_scores']
        )
        
        return True
    
    except Exception as e:
        logger.error(f"Error saving dataset: {e}")
        return False

def main():
    """Main execution"""
    
    logger.info("="*70)
    logger.info("STEP 2: Generate Synthetic PPG Dataset")
    logger.info("="*70)
    
    # Create output directory
    create_output_dir()
    
    # Generate dataset
    signals, metadata = generate_synthetic_dataset(
        n_signals=10000,
        n_samples=512,
        sampling_rate=64
    )
    
    # Save dataset
    if signals is not None:
        save_synthetic_dataset(signals, metadata)
        logger.info("\n✓ Synthetic Dataset Generation Complete")
        return True
    else:
        logger.error("\n✗ Failed to generate synthetic dataset")
        return False

if __name__ == '__main__':
    success = main()
