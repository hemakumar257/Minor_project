import os
import h5py
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from mdi import compute_mdi_for_window
import logging
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')

def process_dataset(filepath, task_type='stress', max_samples=500):
    """
    Computes MDI for a subset of the dataset to save reasonable computation time.
    """
    mdis = []
    labels = []
    
    if not os.path.exists(filepath):
        logging.warning(f"File not found: {filepath}. Cannot compute MDI.")
        return np.array(mdis), np.array(labels)
        
    with h5py.File(filepath, 'r') as hf:
        if 'test' in hf:
            signals = hf['test']['signals'][:]
            lbls = hf['test']['labels'][:]
        elif 'train' in hf:
            signals = hf['train']['signals'][:]
            lbls = hf['train']['labels'][:]
        else:
            return np.array(mdis), np.array(labels)
            
    num_samples = min(max_samples, len(signals))
    
    # Process with progress bar
    for i in tqdm(range(num_samples), desc=f"Processing {os.path.basename(filepath)}"):
        sig = signals[i]
        lbl = lbls[i]
        
        try:
            mdi, features = compute_mdi_for_window(sig, fs=64)
            # Only append if MDI is a valid number (> 0 and not inf/nan)
            if mdi > 0 and not np.isnan(mdi) and not np.isinf(mdi):
                if task_type == 'stress':
                    # Parse stress label
                    y_stress = lbl if isinstance(lbl, (int, float, np.integer, np.floating)) else lbl[0]
                    labels.append(y_stress)
                elif task_type == 'bp':
                    # Parse BP target (we'll use SBP as primary index correlate)
                    y_sbp = lbl[0]
                    labels.append(y_sbp)
                mdis.append(mdi)
        except Exception as e:
            continue
            
    return np.array(mdis), np.array(labels)

def analyze_stress(mdis, labels, output_dir):
    if len(mdis) == 0:
        return
        
    os.makedirs(output_dir, exist_ok=True)
    
    # Assuming labels > 0.5 is Stress
    stressed = mdis[labels > 0.5]
    baseline = mdis[labels <= 0.5]
    
    if len(stressed) > 0 and len(baseline) > 0:
        stat, p_val = stats.mannwhitneyu(stressed, baseline, alternative='two-sided')
        logging.info(f"Stress Analysis: Mann-Whitney U test p-value = {p_val:.4f}")
        
        plt.figure(figsize=(8, 6))
        sns.boxplot(data=[baseline, stressed])
        plt.xticks([0, 1], ['Baseline', 'Stress'])
        plt.ylabel('Microvascular Dysfunction Index (MDI)')
        plt.title('MDI Distribution: Baseline vs Stress')
        
        plt.savefig(os.path.join(output_dir, 'mdi_stress_boxplot.png'), dpi=300)
        plt.close()

def analyze_bp(mdis, labels, output_dir):
    if len(mdis) == 0:
        return
        
    os.makedirs(output_dir, exist_ok=True)
    
    r_val, p_val = stats.pearsonr(mdis, labels)
    rho_val, p_val_spearman = stats.spearmanr(mdis, labels)
    
    logging.info(f"BP Analysis: Pearson r = {r_val:.4f} (p={p_val:.4f})")
    logging.info(f"BP Analysis: Spearman rho = {rho_val:.4f} (p={p_val_spearman:.4f})")
    
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=labels, y=mdis, alpha=0.5)
    plt.xlabel('Systolic Blood Pressure (mmHg)')
    plt.ylabel('Microvascular Dysfunction Index (MDI)')
    plt.title(f'MDI vs SBP (Pearson r={r_val:.2f})')
    
    # Add regression line
    m, b = np.polyfit(labels, mdis, 1)
    plt.plot(labels, m*labels + b, color='red')
    
    plt.savefig(os.path.join(output_dir, 'mdi_bp_scatter.png'), dpi=300)
    plt.close()

def main():
    base_dir = r"c:\Users\annam\OneDrive\Desktop\PPG"
    processed_dir = os.path.join(base_dir, 'data', 'processed')
    output_dir = os.path.join(base_dir, 'evaluation', 'mdi')
    
    os.makedirs(output_dir, exist_ok=True)
    
    logging.info("Starting MDI Analysis Pipeline...")
    
    # 1. Stress Validation (WESAD)
    wesad_path = os.path.join(processed_dir, 'wesad_processed.h5')
    logging.info("Processing WESAD dataset for Stress Validation...")
    mdis_stress, lbls_stress = process_dataset(wesad_path, task_type='stress', max_samples=1000)
    
    # Save raw array for later
    if len(mdis_stress) > 0:
        np.save(os.path.join(output_dir, 'wesad_mdis.npy'), mdis_stress)
        np.save(os.path.join(output_dir, 'wesad_labels.npy'), lbls_stress)
        analyze_stress(mdis_stress, lbls_stress, output_dir)
        
    # 2. BP Validation (BP Assessment)
    bp_path = os.path.join(processed_dir, 'bp_assessment_processed.h5')
    logging.info("Processing BP dataset for BP Validation...")
    mdis_bp, lbls_bp = process_dataset(bp_path, task_type='bp', max_samples=1000)
    
    if len(mdis_bp) > 0:
        np.save(os.path.join(output_dir, 'bp_mdis.npy'), mdis_bp)
        np.save(os.path.join(output_dir, 'bp_labels.npy'), lbls_bp)
        analyze_bp(mdis_bp, lbls_bp, output_dir)
        
    logging.info(f"Analysis complete. Results stored in {output_dir}")

if __name__ == "__main__":
    main()
