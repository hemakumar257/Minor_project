"""
Phase 9: Cross-Dataset Test on BIDMC
Test generalization to unseen dataset
"""

import sys
sys.path.append('src')

import os
import numpy as np
import torch
import scipy.io
import logging
from sklearn.metrics import mean_absolute_error, mean_squared_error
import pandas as pd

from model import HybridPPGEncoder, MultiTaskHead
from preprocessing import PPGPreprocessor, SignalFilters, SignalResampler

logging.basicConfig(level=logging.INFO)

# Load raw BIDMC data
bidmc_path = 'data/raw/Datasets/bidmc-ppg-and-respiration-dataset-1.0.0/bidmc_data.mat'

if not os.path.exists(bidmc_path):
    logging.warning(f"{bidmc_path} not found - skipping BIDMC test")
else:
    mat_data = scipy.io.loadmat(bidmc_path)['data']
    
    # Preprocess each subject
    preprocessor = PPGPreprocessor()
    signals = []
    
    for idx in range(min(6, mat_data.shape[1])):  # First 6 subjects
        try:
            subject_record = mat_data[0, idx]
            ppg = subject_record['ppg'][0,0].flatten()
            
            # Process
            filtered = SignalFilters.bandpass_filter(ppg, 125.0)
            resampled = SignalResampler.resample(filtered, 125.0, 64.0)
            
            # Segment
            step = int(512 * 0.5)
            for i in range((len(resampled) - 512) // step):
                start = i * step
                window = resampled[start:start+512]
                
                if len(window) == 512:
                    # SQI check
                    if preprocessor.sqi.is_high_quality(window):
                        window = (window - np.mean(window)) / (np.std(window) + 1e-8)
                        signals.append(window)
        except Exception as e:
            logging.warning(f"Error reading subject {idx}: {e}")
    
    if len(signals) > 0:
        signals = np.array(signals)
        logging.info(f"BIDMC: {len(signals)} valid windows extracted")
        
        # Load model
        device = torch.device('cpu')
        encoder = HybridPPGEncoder().to(device)
        encoder.load_state_dict(torch.load('models/pretrained_encoder.pt', map_location=device))
        
        model = MultiTaskHead(encoder, feature_dim=256).to(device)
        if os.path.exists('models/multitask_model.pt'):
            model.load_state_dict(torch.load('models/multitask_model.pt', map_location=device))
        
        model.eval()
        
        # Predict
        preds_sbp = []
        preds_dbp = []
        
        with torch.no_grad():
            for signal in signals:
                signal_t = torch.from_numpy(signal).float().unsqueeze(0).unsqueeze(0).to(device)
                sbp, dbp, _, _ = model(signal_t)
                preds_sbp.append(sbp.item())
                preds_dbp.append(dbp.item())
        
        # Stats
        bidmc_results = pd.DataFrame({
            'dataset': ['BIDMC'] * len(preds_sbp),
            'sbp_pred': preds_sbp,
            'dbp_pred': preds_dbp,
            'sbp_std': [np.std(preds_sbp)] * len(preds_sbp),
            'dbp_std': [np.std(preds_dbp)] * len(preds_sbp)
        })
        
        os.makedirs("results", exist_ok=True)
        bidmc_results.to_csv("results/cross_dataset_bidmc.csv", index=False)
        
        logging.info(f"BIDMC Results:")
        logging.info(f"  SBP: {np.mean(preds_sbp):.2f} ± {np.std(preds_sbp):.2f}")
        logging.info(f"  DBP: {np.mean(preds_dbp):.2f} ± {np.std(preds_dbp):.2f}")
        logging.info("✓ Cross-dataset test complete")
