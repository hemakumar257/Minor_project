"""
Phase 6 & 7: MDI Computation and Validation
MDI = 0.3*RI + 0.2*SI + 0.3*entropy + 0.2*harmonic_ratio
"""

import sys
sys.path.append('src')

import os
import numpy as np
import h5py
import pandas as pd
import logging
from scipy import signal
from scipy.stats import entropy
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler

logging.basicConfig(level=logging.INFO)

def compute_ri(window):
    """Reflection Index = diastolic_peak / systolic_peak"""
    try:
        # Find peaks
        peaks, _ = signal.find_peaks(window, height=0)
        if len(peaks) < 2:
            return 0.5
        sorted_peaks = np.sort(window[peaks])
        if len(sorted_peaks) < 2:
            return 0.5
        systolic = sorted_peaks[-1]
        diastolic = sorted_peaks[-2]
        if systolic == 0:
            return 0.5
        return min(diastolic / abs(systolic), 1.0)
    except:
        return 0.5

def compute_si(window, height=1.7):
    """Stiffness Index = height / time_to_peak"""
    try:
        # Time to peak (in ms, assume 64Hz = 15.625ms per sample)
        peaks, _ = signal.find_peaks(window)
        if len(peaks) == 0:
            return 0.5
        time_to_peak = peaks[0] / 64.0  # Convert to seconds
        if time_to_peak == 0:
            return 0.5
        si = height / (time_to_peak + 1e-6)
        return min(si / 10, 1.0)  # Normalize
    except:
        return 0.5

def compute_entropy(window):
    """Sample entropy (normalized)"""
    try:
        hist,  _ = np.histogram(window, bins=32)
        hist = hist / hist.sum()
        ent = entropy(hist)
        return ent / np.log(32)  # Normalize to [0, 1]
    except:
        return 0.5

def compute_harmonic_ratio(window):
    """Power of 2nd harmonic / power of 1st harmonic"""
    try:
        fft = np.abs(np.fft.fft(window))
        freqs = np.fft.fftfreq(len(window), 1/64)  # 64Hz sampling
        
        # Find dominant frequency
        peak_freq_idx = np.argmax(fft[:len(fft)//2])
        f_dominant = abs(freqs[peak_freq_idx])
        
        if f_dominant < 0.5:
            return 0.5
        
        # Power at 1st and 2nd harmonic
        p1_idx = np.argmin(np.abs(freqs - f_dominant))
        p2_idx = np.argmin(np.abs(freqs - 2*f_dominant))
        
        p1 = fft[p1_idx] ** 2
        p2 = fft[p2_idx] ** 2
        
        if p1 == 0:
            return 0.5
        hr = p2 / p1
        return min(hr, 1.0)
    except:
        return 0.5

def compute_mdi(window):
    """Multimodal Digital Index"""
    ri = compute_ri(window)
    si = compute_si(window)
    ent = compute_entropy(window)
    hr = compute_harmonic_ratio(window)
    
    mdi = 0.3*ri + 0.2*si + 0.3*ent + 0.2*hr
    return np.clip(mdi, 0, 1)

logging.info("Computing MDI scores...")

mdi_data = []

for ds in ['wesad', 'bp_assessment', 'vitaldb']:
    path = f'data/processed/{ds}_processed.h5'
    if not os.path.exists(path):
        logging.warning(f"{path} not found")
        continue
    
    with h5py.File(path, 'r') as f:
        for split in ['train', 'val', 'test']:
            if split not in f:
                continue
            
            signals = f[split]['signals'][:]
            labels = f[split]['labels'][:]
            
            for idx, window in enumerate(signals):
                mdi = compute_mdi(window)
                
                if ds == 'bp_assessment' and isinstance(labels[idx], np.ndarray):
                    sbp, dbp = labels[idx][0], labels[idx][1]
                    stress_label = 0
                else:
                    sbp, dbp = np.nan, np.nan
                    stress_label = labels[idx] if ds == 'wesad' else 0
                
                mdi_data.append({
                    'dataset': ds,
                    'split': split,
                    'window_idx': idx,
                    'mdi': mdi,
                    'stress_label': stress_label,
                    'sbp': sbp,
                    'dbp': dbp
                })

df_mdi = pd.DataFrame(mdi_data)

# Normalize MDI across entire dataset
scaler = MinMaxScaler()
df_mdi['mdi_norm'] = scaler.fit_transform(df_mdi[['mdi']])

# Save
os.makedirs("results", exist_ok=True)
df_mdi.to_csv("results/mdi_scores.csv", index=False)
logging.info(f"✓ MDI scores saved: {len(df_mdi)} windows")
logging.info(f"  MDI range: [{df_mdi['mdi'].min():.3f}, {df_mdi['mdi'].max():.3f}]")

# Validation Tests
logging.info("\n=== MDI VALIDATION ===")

# Test 1: MDI vs Stress
from scipy.stats import ttest_ind, pearsonr

stress_data = df_mdi[df_mdi['stress_label'] > 0]['mdi_norm'].values
non_stress_data = df_mdi[df_mdi['stress_label'] == 0]['mdi_norm'].values

if len(stress_data) > 0 and len(non_stress_data) > 0:
    t_stat, p_val = ttest_ind(stress_data, non_stress_data)
    cohens_d = (stress_data.mean() - non_stress_data.mean()) / np.sqrt((stress_data.std()**2 + non_stress_data.std()**2) / 2)
    logging.info(f"1. MDI vs Stress: t={t_stat:.3f}, p={p_val:.4f}, Cohen's d={cohens_d:.3f}")
    
    # Plot
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.boxplot([stress_data, non_stress_data], labels=['Stress', 'Non-Stress'])
    ax.set_ylabel('MDI (normalized)')
    ax.set_title('MDI vs Stress Label')
    plt.savefig('results/mdi_vs_stress.png', dpi=100)
    plt.close()

# Test 2: MDI vs BP
bp_data = df_mdi.dropna(subset=['sbp', 'dbp'])
if len(bp_data) > 2:
    r_sbp, p_sbp = pearsonr(bp_data['mdi_norm'], bp_data['sbp'])
    r_dbp, p_dbp = pearsonr(bp_data['mdi_norm'], bp_data['dbp'])
    logging.info(f"2. MDI vs SBP: r={r_sbp:.3f}, p={p_sbp:.4f}")
    logging.info(f"   MDI vs DBP: r={r_dbp:.3f}, p={p_dbp:.4f}")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.scatter(bp_data['mdi_norm'], bp_data['sbp'], alpha=0.5)
    ax1.set_xlabel('MDI'), ax1.set_ylabel('SBP')
    ax2.scatter(bp_data['mdi_norm'], bp_data['dbp'], alpha=0.5)
    ax2.set_xlabel('MDI'), ax2.set_ylabel('DBP')
    plt.tight_layout()
    plt.savefig('results/mdi_vs_bp.png', dpi=100)
    plt.close()

# Plot MDI distribution
fig, ax = plt.subplots(1, 1, figsize=(8, 5))
ax.hist(df_mdi['mdi_norm'], bins=30, alpha=0.7, edgecolor='black')
ax.set_xlabel('MDI (normalized)')
ax.set_ylabel('Frequency')
ax.set_title('MDI Distribution')
plt.savefig('results/mdi_histogram.png', dpi=100)
plt.close()

logging.info("✓ MDI validation complete - plots saved to results/")
