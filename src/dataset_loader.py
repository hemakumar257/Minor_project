import os
import numpy as np
import pandas as pd
import pickle
import scipy.io
import torch
from torch.utils.data import Dataset, DataLoader
from abc import ABC, abstractmethod
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class BaseLoader(ABC):
    """
    Abstract base class for dataset loaders.
    """
    def __init__(self, base_path):
        self.base_path = base_path

    @abstractmethod
    def load_subject(self, subject_id):
        pass

    @abstractmethod
    def get_subject_ids(self):
        pass

    def load_all(self):
        for sid in self.get_subject_ids():
            yield self.load_subject(sid)

class PPGDaLiALoader(BaseLoader):
    """
    Loader for PPG-DaLiA dataset.
    Extracts PPG (wrist BVP) and activity labels.
    """
    def get_subject_ids(self):
        return [f"S{i}" for i in range(1, 16)]

    def load_subject(self, subject_id):
        path = os.path.join(self.base_path, "data", "PPG_FieldStudy", subject_id, f"{subject_id}.pkl")
        if not os.path.exists(path):
            return None
        
        with open(path, 'rb') as f:
            data = pickle.load(f, encoding='latin1')
        
        # PPG is typically 'wrist' -> 'BVP'
        raw_ppg = data['signal']['wrist']['BVP'].flatten()
        # Labels are in 'label' (Activity)
        labels = data['label']
        
        return {
            'signal': raw_ppg,
            'label': labels,
            'metadata': {
                'subject_id': subject_id,
                'dataset_name': 'PPG-DaLiA',
                'fs': 64.0
            }
        }

class WESADLoader(BaseLoader):
    """
    Loader for WESAD dataset.
    Extracts PPG (wrist BVP) and stress labels.
    """
    def get_subject_ids(self):
        # WESAD subjects are irregularly numbered
        return [d for d in os.listdir(self.base_path) if d.startswith('S') and os.path.isdir(os.path.join(self.base_path, d))]

    def load_subject(self, subject_id):
        path = os.path.join(self.base_path, subject_id, f"{subject_id}.pkl")
        if not os.path.exists(path):
            return None
            
        with open(path, 'rb') as f:
            data = pickle.load(f, encoding='latin1')
            
        # PPG is 'signal' -> 'wrist' -> 'BVP'
        raw_ppg = data['signal']['wrist']['BVP'].flatten()
        # Labels are 'label' (Stress)
        labels = data['label']
        
        return {
            'signal': raw_ppg,
            'label': labels,
            'metadata': {
                'subject_id': subject_id,
                'dataset_name': 'WESAD',
                'fs': 64.0
            }
        }

class VitalDBLoader(BaseLoader):
    """
    Loader for VitalDB dataset.
    Extracts signal from local .npy files.
    """
    def get_subject_ids(self):
        files = [f for f in os.listdir(self.base_path) if f.endswith('.npy')]
        return [f.split('_')[1] for f in files]

    def load_subject(self, subject_id):
        # Translate ID back to filename
        file_path = os.path.join(self.base_path, f"case_{int(subject_id):04d}_ppg.npy")
        if not os.path.exists(file_path):
            return None
            
        signal = np.load(file_path)
        
        return {
            'signal': signal,
            'label': None,
            'metadata': {
                'subject_id': subject_id,
                'dataset_name': 'VitalDB',
                'fs': 100.0
            }
        }

class BPDatasetLoader(BaseLoader):
    """
    Loader for the BP Assessment dataset.
    Extracts PPG and SBP/DBP labels.
    """
    def __init__(self, base_path):
        super().__init__(base_path)
        metadata_path = os.path.join(base_path, "Datos_Registros_PPG.xlsx")
        self.df_meta = pd.read_excel(metadata_path)

    def get_subject_ids(self):
        return self.df_meta['record #'].tolist()

    def load_subject(self, subject_id):
        # CSV files are in Dataset/PPG_csv/
        csv_path = os.path.join(self.base_path, "Dataset", "PPG_csv", f"{subject_id}.csv")
        if not os.path.exists(csv_path):
            return None
            
        signal = pd.read_csv(csv_path, header=None).values.flatten()
        
        # Get labels from metadata
        row = self.df_meta[self.df_meta['record #'] == subject_id]
        sbp = row['Systolic BP'].values[0]
        dbp = row['Diastolic BP'].values[0]
        
        return {
            'signal': signal,
            'label': np.array([sbp, dbp]),
            'metadata': {
                'subject_id': subject_id,
                'dataset_name': 'BP-Assessment',
                'fs': 1000.0 # Standard FS for this dataset if unknown
            }
        }

class BIDMCLoader(BaseLoader):
    """
    Loader for BIDMC clinical dataset.
    Extracts PPG for generalization/testing.
    """
    def __init__(self, base_path):
        super().__init__(base_path)
        self.data_path = os.path.join(base_path, "bidmc_data.mat")
        if os.path.exists(self.data_path):
            self.mat_data = scipy.io.loadmat(self.data_path)['data']
        else:
            self.mat_data = None

    def get_subject_ids(self):
        if self.mat_data is None: return []
        return [f"bidmc{i:02d}" for i in range(1, self.mat_data.shape[1] + 1)]

    def load_subject(self, subject_id):
        idx = int(subject_id.replace("bidmc", "")) - 1
        # Each cell contains fix, ppg, ekg, ref
        subject_record = self.mat_data[0, idx]
        ppg = subject_record['ppg'][0,0].flatten()
        
        return {
            'signal': ppg,
            'label': None,
            'metadata': {
                'subject_id': subject_id,
                'dataset_name': 'BIDMC',
                'fs': 125.0
            }
        }

class UnifiedDataLoader:
    """
    Centralized loader to combine and select datasets.
    """
    def __init__(self, root_path):
        self.root_path = root_path
        self.loaders = {
            'ppg_dalia': PPGDaLiALoader(os.path.join(root_path, 'data')),
            'wesad': WESADLoader(os.path.join(root_path, 'WESAD')),
            'vitaldb': VitalDBLoader(os.path.join(root_path, 'vitaldb')),
            'bp_assessment': BPDatasetLoader(os.path.join(root_path, 'PPG-based-BP-assessment-main')),
            'bidmc': BIDMCLoader(os.path.join(root_path, 'bidmc-ppg-and-respiration-dataset-1.0.0'))
        }

    def load_dataset(self, name):
        if name not in self.loaders:
            raise ValueError(f"Dataset {name} not supported.")
        return self.loaders[name].load_all()

    def load_single_subject(self, dataset_name, subject_id):
        return self.loaders[dataset_name].load_subject(subject_id)

    def load_all_combined(self):
        """Yields all subjects from all datasets (useful for SSL)."""
        stats = {}
        for name, loader in self.loaders.items():
            logging.info(f"--- Loading Dataset: {name} ---")
            count = 0
            for subject in loader.load_all():
                if subject:
                    count += 1
                    yield subject
                else:
                    logging.warning(f"Error loading a subject in {name}. Skipping.")
            stats[name] = count
            logging.info(f"Successfully loaded {count} subjects from {name}.")
        
        logging.info("Multi-dataset load complete.")
        for name, count in stats.items():
            logging.info(f" - {name}: {count} subjects")

    def save_combined_raw(self, output_path="data/raw/combined/all_signals.npy"):
        """
        Loads all datasets and saves the signals into a single large .npy file.
        Useful for self-supervised learning initialization.
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        all_signals = []
        
        for subject in self.load_all_combined():
            if subject and 'signal' in subject:
                # We flatten/standardize here or leave for preprocessing
                all_signals.append(subject['signal'])
        
        # Note: raw signals may have different lengths, 
        # so we save as a list of arrays or handled as a jagged array
        np.save(output_path, np.array(all_signals, dtype=object))
        logging.info(f"Saved combined raw signals to {output_path}")

# PyTorch Dataset for later phases
class PPGDataset(Dataset):
    def __init__(self, signals, labels=None):
        self.signals = signals
        self.labels = labels

    def __len__(self):
        return len(self.signals)

    def __getitem__(self, idx):
        # Ensure x is 2D: [1, T]
        x = self.signals[idx]
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).float()
        else:
            x = torch.tensor(x, dtype=torch.float)
            
        if x.ndim == 1:
            x = x.unsqueeze(0)
            
        if self.labels is not None:
            y = torch.tensor(self.labels[idx], dtype=torch.float)
            return x, y
        return x

if __name__ == "__main__":
    # Example usage for Phase 2: Data Collection and Integration
    root = "data/raw/Datasets"
    unified = UnifiedDataLoader(root)
    
    # 1. Load a specific dataset (WESAD)
    logging.info("EXAMPLE 1: Loading WESAD subject...")
    wesad_subjects = list(unified.load_dataset('wesad'))
    if wesad_subjects:
        sub = wesad_subjects[0]
        print(f"Dataset: {sub['metadata']['dataset_name']}")
        print(f"Subject: {sub['metadata']['subject_id']}")
        print(f"Signal shape: {sub['signal'].shape}")
        print(f"Labels type: {type(sub['label'])}")

    # 2. Load all datasets combined for SSL
    logging.info("\nEXAMPLE 2: Combined loading summary...")
    # Just show stats without loading everything to memory
    count = 0
    for sub in unified.load_all_combined():
        count += 1
        if count % 20 == 0:
            print(f"Total samples processed so far: {count}")
        if count >= 100: break # Limit for example
    
    print(f"\nFinal count for demo: {count}")
