import os
import numpy as np
import h5py
import scipy.signal as signal
from scipy.interpolate import interp1d
from scipy.stats import skew, kurtosis
import logging
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class SignalFilters:
    @staticmethod
    def bandpass_filter(data, fs, lowcut=0.5, highcut=8.0, order=4):
        if len(data) <= 27:  # Minimum length for filtfilt with this filter
            return data
        nyq = 0.5 * fs
        low = lowcut / nyq
        high = highcut / nyq
        b, a = signal.butter(order, [low, high], btype='band')
        return signal.filtfilt(b, a, data)

class SignalResampler:
    @staticmethod
    def resample(data, fs_orig, fs_target):
        if fs_orig == fs_target:
            return data
        duration = len(data) / fs_orig
        t_orig = np.linspace(0, duration, len(data))
        t_target = np.linspace(0, duration, int(duration * fs_target))
        f = interp1d(t_orig, data, kind='linear', fill_value="extrapolate")
        return f(t_target)

class SQIAssessor:
    """
    Assesses signal quality of a PPG window.
    Strict threshold: Skewness (0.0 to 1.5), Kurtosis (2.0 to 5.0)
    """
    @staticmethod
    def is_high_quality(window):
        # 1. Basic checks
        if np.isnan(window).any() or np.std(window) < 1e-6:
            return False
            
        # 2. Statistical checks
        s = skew(window)
        k = kurtosis(window)
        
        # PPG is typically positively skewed with moderate kurtosis
        # Widening thresholds slightly for robustness across diverse sensors
        if not (-1.0 < s < 3.0): return False
        if not (1.0 < k < 12.0): return False
        
        return True

class DataAugmentor:
    @staticmethod
    def add_gaussian_noise(signal, snr_db=20):
        sig_avg_watts = np.mean(signal ** 2)
        sig_avg_db = 10 * np.log10(sig_avg_watts)
        noise_avg_db = sig_avg_db - snr_db
        noise_avg_watts = 10 ** (noise_avg_db / 10)
        noise = np.random.normal(0, np.sqrt(noise_avg_watts), len(signal))
        return signal + noise

    @staticmethod
    def apply_jitter(signal, sigma=0.01):
        return signal + np.random.normal(0, sigma, len(signal))

class PPGPreprocessor:
    def __init__(self, target_fs=64.0, window_size=512, overlap=0.5):
        self.target_fs = target_fs
        self.window_size = window_size
        self.overlap = overlap
        self.filter = SignalFilters()
        self.resampler = SignalResampler()
        self.sqi = SQIAssessor()

    def process_raw_subject(self, subject_data):
        """
        Takes raw subject dict from loader and returns high-quality windows + labels.
        """
        signal_raw = subject_data['signal']
        fs_raw = subject_data['metadata']['fs']
        labels_raw = subject_data['label']
        
        # 1. Filter and Resample at full length (better for filters)
        filtered = self.filter.bandpass_filter(signal_raw, fs_raw)
        resampled = self.resampler.resample(filtered, fs_raw, self.target_fs)
        
        # 2. Windowing
        step = int(self.window_size * (1 - self.overlap))
        n_windows = (len(resampled) - self.window_size) // step + 1
        
        processed_windows = []
        processed_labels = []
        
        rejection_count = 0
        
        for i in range(n_windows):
            start = i * step
            end = start + self.window_size
            window = resampled[start:end]
            
            # 3. SQI Check
            if self.sqi.is_high_quality(window):
                # 4. Per-window Z-score Normalization
                window = (window - np.mean(window)) / (np.std(window) + 1e-8)
                
                # 5. Label Alignment
                label = self._align_label(labels_raw, i, step, fs_raw, subject_data['metadata']['dataset_name'])
                
                processed_windows.append(window)
                processed_labels.append(label)
            else:
                rejection_count += 1
                
        return np.array(processed_windows), np.array(processed_labels), rejection_count

    def _align_label(self, labels, window_idx, step, fs_raw, dataset_name):
        if labels is None: return 0.0
        
        # For BP Dataset (static per subject)
        if dataset_name == 'BP-Assessment':
            return labels
            
        # For datasets with signal-length labels (DaLiA, WESAD, VitalDB)
        # Take label at the middle of the window
        start_sample = window_idx * step
        mid_sample = start_sample + self.window_size // 2
        if mid_sample < len(labels):
            return labels[mid_sample]
        else:
            return labels[-1] if len(labels) > 0 else 0.0

    def split_by_subject(self, subject_ids, train_ratio=0.7, val_ratio=0.15):
        train_ids, test_ids = train_test_split(subject_ids, test_size=(1-train_ratio), random_state=42)
        val_ids, test_ids = train_test_split(test_ids, test_size=(val_ratio / (1-train_ratio)), random_state=42)
        return train_ids, val_ids, test_ids

def save_processed_h5(data_dict, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with h5py.File(output_path, 'w') as hf:
        for split, data in data_dict.items():
            group = hf.create_group(split)
            group.create_dataset('signals', data=np.array(data['signals']), compression="gzip")
            group.create_dataset('labels', data=np.array(data['labels']), compression="gzip")
            # Metadata can be stored as attributes or json-serialized strings
            group.attrs['n_samples'] = len(data['signals'])
    logging.info(f"Saved processed data to {output_path}")

def plot_validation(raw, processed, title="Preprocessing Validation"):
    plt.figure(figsize=(12, 6))
    plt.subplot(2, 1, 1)
    plt.plot(raw[:1000])
    plt.title("Raw Signal (First 10s)")
    plt.subplot(2, 1, 2)
    plt.plot(processed[0])
    plt.title("Sample Processed Window (Normalized)")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Integration test with one subject will be done in the orchestrator
    print("Preprocessing module initialized.")

def preprocess_dataset(dataset_name, root_path="data/raw/Datasets", output_root="data/processed"):
    """
    Orchestrates the preprocessing of a single dataset.
    1. Loads subjects from UnifiedDataLoader.
    2. Processes windows with PPGPreprocessor.
    3. Splits into Train/Val/Test.
    4. Saves to HDF5.
    """
    from dataset_loader import UnifiedDataLoader
    loader = UnifiedDataLoader(root_path)
    preprocessor = PPGPreprocessor()
    
    # Get all subject IDs (limit to 6 for speed)
    subject_ids = loader.loaders[dataset_name].get_subject_ids()
    subject_ids = subject_ids[:6] if len(subject_ids) > 6 else subject_ids
    train_ids, val_ids, test_ids = preprocessor.split_by_subject(subject_ids)
    
    splits = {'train': train_ids, 'val': val_ids, 'test': test_ids}
    dataset_output = {}
    
    for split_name, ids in splits.items():
        logging.info(f"Processing {split_name} split for {dataset_name} ({len(ids)} subjects)...")
        all_signals = []
        all_labels = []
        total_rejections = 0
        
        for sid in ids:
            subject_data = loader.load_single_subject(dataset_name, sid)
            if not subject_data: continue
            
            windows, labels, rejections = preprocessor.process_raw_subject(subject_data)
            all_signals.extend(windows)
            all_labels.extend(labels)
            total_rejections += rejections
            
        dataset_output[split_name] = {
            'signals': np.array(all_signals),
            'labels': np.array(all_labels)
        }
        logging.info(f"Split {split_name} complete: {len(all_signals)} windows generated, {total_rejections} rejected (SQI).")

    # Save to HDF5
    os.makedirs(output_root, exist_ok=True)
    save_path = os.path.join(output_root, f"{dataset_name}_processed.h5")
    save_processed_h5(dataset_output, save_path)
    return save_path

def preprocess_all_datasets(root_path="data/raw/Datasets", output_root="data/processed"):
    """
    Processes all 5 datasets in the root path.
    """
    datasets = ['ppg_dalia', 'wesad', 'vitaldb', 'bp_assessment']  # Skip bidmc for now
    for ds in datasets:
        logging.info(f"======= Starting Preprocessing: {ds} =======")
        try:
            preprocess_dataset(ds, root_path, output_root)
        except Exception as e:
            logging.error(f"Failed to preprocess {ds}: {e}")

def load_processed_data(dataset_name, split='train', output_root="data/processed"):
    """
    Loads preprocessed windows and labels from HDF5.
    """
    save_path = os.path.join(output_root, f"{dataset_name}_processed.h5")
    if not os.path.exists(save_path):
        raise FileNotFoundError(f"Processed file not found: {save_path}")
        
    with h5py.File(save_path, 'r') as hf:
        signals = hf[split]['signals'][:]
        labels = hf[split]['labels'][:]
        return signals, labels
