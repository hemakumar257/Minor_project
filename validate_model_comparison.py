"""
================================================================================
PRE-FLIGHT VALIDATION & VERIFICATION
Model Comparison Framework - Data Validation & System Check
================================================================================
"""

import os
import numpy as np
import pandas as pd
import torch
import json
import logging
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s: %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================================
# VALIDATION CHECKS
# ============================================================================

class PreFlightValidation:
    """Comprehensive pre-flight validation"""
    
    def __init__(self):
        self.checks_passed = []
        self.checks_failed = []
        self.warnings = []
    
    def check_file_exists(self, filepath, name):
        """Check if file exists"""
        if os.path.exists(filepath):
            logger.info(f"✓ {name}: Found at {filepath}")
            self.checks_passed.append(f"{name} found")
            return True
        else:
            logger.error(f"✗ {name}: NOT FOUND at {filepath}")
            self.checks_failed.append(f"{name} missing")
            return False
    
    def check_directory_exists(self, dirpath, name):
        """Check if directory exists"""
        if os.path.isdir(dirpath):
            logger.info(f"✓ {name}: Found at {dirpath}")
            self.checks_passed.append(f"{name} directory found")
            return True
        else:
            logger.info(f"⊙ {name}: Creating directory {dirpath}")
            os.makedirs(dirpath, exist_ok=True)
            self.checks_passed.append(f"{name} directory created")
            return True
    
    def check_numpy_file(self, filepath, name, expected_ndim=None, expected_shape=None):
        """Validate numpy file"""
        try:
            data = np.load(filepath)
            
            logger.info(f"✓ {name}:")
            logger.info(f"    Shape: {data.shape}")
            logger.info(f"    Dtype: {data.dtype}")
            logger.info(f"    Size: {data.nbytes / 1024 / 1024:.2f} MB")
            
            # Check for NaN and Inf
            nan_count = np.isnan(data).sum()
            inf_count = np.isinf(data).sum()
            
            if nan_count > 0:
                logger.warning(f"    ⚠ Found {nan_count} NaN values")
                self.warnings.append(f"{name} contains {nan_count} NaN values")
            else:
                logger.info(f"    ✓ No NaN values")
            
            if inf_count > 0:
                logger.warning(f"    ⚠ Found {inf_count} Inf values")
                self.warnings.append(f"{name} contains {inf_count} Inf values")
            else:
                logger.info(f"    ✓ No Inf values")
            
            # Check dimensions
            if expected_ndim and data.ndim != expected_ndim:
                logger.warning(f"    ⚠ Expected {expected_ndim}D, got {data.ndim}D")
                self.warnings.append(f"{name} has {data.ndim}D shape")
            
            # Check specific shape
            if expected_shape:
                if len(expected_shape) == len(data.shape):
                    for i, (expected, actual) in enumerate(zip(expected_shape, data.shape)):
                        if expected is not None and actual != expected:
                            logger.warning(f"    ⚠ Dimension {i}: expected {expected}, got {actual}")
                            self.warnings.append(f"{name} shape mismatch on dim {i}")
            
            self.checks_passed.append(f"{name} is valid numpy file")
            return True
        
        except Exception as e:
            logger.error(f"✗ {name}: Failed to load - {str(e)}")
            self.checks_failed.append(f"{name} failed to load")
            return False
    
    def check_pytorch_model(self, filepath, name):
        """Validate PyTorch model"""
        try:
            model = torch.load(filepath, map_location='cpu')
            
            if isinstance(model, dict):
                logger.info(f"✓ {name}: PyTorch checkpoint (dict)")
                logger.info(f"    Keys: {list(model.keys())}")
                
                if 'model_state_dict' in model:
                    logger.info(f"    ✓ Contains model_state_dict")
                if 'optimizer_state_dict' in model:
                    logger.info(f"    ✓ Contains optimizer_state_dict")
                if 'epoch' in model:
                    logger.info(f"    ✓ Epoch: {model['epoch']}")
            else:
                logger.info(f"✓ {name}: PyTorch model object")
            
            logger.info(f"    File size: {os.path.getsize(filepath) / 1024 / 1024:.2f} MB")
            
            self.checks_passed.append(f"{name} is valid PyTorch file")
            return True
        
        except Exception as e:
            logger.error(f"✗ {name}: Failed to load - {str(e)}")
            self.checks_failed.append(f"{name} failed to load")
            return False
    
    def check_dependencies(self):
        """Check Python dependencies"""
        dependencies = {
            'numpy': None,
            'pandas': None,
            'torch': None,
            'sklearn': 'scikit-learn',
            'matplotlib': None,
            'seaborn': None
        }
        
        logger.info("\nChecking dependencies:")
        
        for module, name in dependencies.items():
            try:
                __import__(module)
                display_name = name if name else module
                logger.info(f"✓ {display_name}: Installed")
                self.checks_passed.append(f"{display_name} installed")
            except ImportError:
                display_name = name if name else module
                logger.error(f"✗ {display_name}: NOT INSTALLED")
                self.checks_failed.append(f"{display_name} missing")
    
    def check_disk_space(self):
        """Check available disk space"""
        try:
            import shutil
            
            total, used, free = shutil.disk_usage('.')
            free_gb = free / (1024**3)
            
            logger.info(f"✓ Disk space: {free_gb:.2f} GB available")
            
            if free_gb < 1:
                logger.warning(f"   ⚠ Less than 1 GB available")
                self.warnings.append("Low disk space")
            else:
                self.checks_passed.append(f"Disk space sufficient ({free_gb:.2f} GB)")
        
        except Exception as e:
            logger.warning(f"Could not check disk space: {e}")
    
    def check_gpu_availability(self):
        """Check GPU availability"""
        if torch.cuda.is_available():
            logger.info(f"✓ GPU available: {torch.cuda.get_device_name(0)}")
            logger.info(f"  CUDA version: {torch.version.cuda}")
            self.checks_passed.append("GPU available")
        else:
            logger.info("⊙ GPU not available (will use CPU)")
            self.checks_passed.append("CPU available")
    
    def run_all_checks(self):
        """Run all validation checks"""
        
        logger.info("="*80)
        logger.info("PRE-FLIGHT VALIDATION")
        logger.info("="*80)
        
        # 1. Check dataset
        logger.info("\n1. Checking Dataset Files:")
        logger.info("-" * 80)
        self.check_file_exists(
            'data/processed/all_ppg_ssl.npy',
            'PPG Dataset'
        )
        self.check_numpy_file(
            'data/processed/all_ppg_ssl.npy',
            'PPG Dataset',
            expected_ndim=2
        )
        
        # 2. Check encoder
        logger.info("\n2. Checking Encoder Model:")
        logger.info("-" * 80)
        self.check_file_exists(
            'models/ssl_encoder_best.pt',
            'SSL Encoder'
        )
        self.check_pytorch_model(
            'models/ssl_encoder_best.pt',
            'SSL Encoder'
        )
        
        # 3. Check output directories
        logger.info("\n3. Checking Output Directories:")
        logger.info("-" * 80)
        self.check_directory_exists('data/processed', 'Data directory')
        self.check_directory_exists('results', 'Results directory')
        self.check_directory_exists('logs', 'Logs directory')
        
        # 4. Check dependencies
        self.check_dependencies()
        
        # 5. Check system resources
        logger.info("\n4. Checking System Resources:")
        logger.info("-" * 80)
        self.check_disk_space()
        self.check_gpu_availability()
        
        # Summary
        logger.info("\n" + "="*80)
        logger.info("VALIDATION SUMMARY")
        logger.info("="*80)
        
        logger.info(f"\n✓ Passed: {len(self.checks_passed)}")
        for check in self.checks_passed:
            logger.info(f"  • {check}")
        
        if self.checks_failed:
            logger.error(f"\n✗ Failed: {len(self.checks_failed)}")
            for check in self.checks_failed:
                logger.error(f"  • {check}")
        else:
            logger.info(f"\n✗ Failed: 0")
        
        if self.warnings:
            logger.warning(f"\n⚠ Warnings: {len(self.warnings)}")
            for warning in self.warnings:
                logger.warning(f"  • {warning}")
        else:
            logger.info(f"\n⚠ Warnings: 0")
        
        # Final status
        if len(self.checks_failed) == 0:
            logger.info("\n" + "="*80)
            logger.info("STATUS: ✓ ALL CHECKS PASSED - READY TO RUN")
            logger.info("="*80)
            return True
        else:
            logger.info("\n" + "="*80)
            logger.info("STATUS: ✗ SOME CHECKS FAILED - PLEASE FIX BEFORE RUNNING")
            logger.info("="*80)
            return False

# ============================================================================
# DATA STATISTICS
# ============================================================================

class DataStatistics:
    """Compute and report data statistics"""
    
    @staticmethod
    def analyze_dataset():
        """Analyze dataset statistics"""
        
        logger.info("\n" + "="*80)
        logger.info("DATASET STATISTICS")
        logger.info("="*80)
        
        if not os.path.exists('data/processed/all_ppg_ssl.npy'):
            logger.warning("Dataset not found")
            return
        
        data = np.load('data/processed/all_ppg_ssl.npy')
        
        logger.info(f"\nDataset Shape: {data.shape}")
        logger.info(f"  Samples: {data.shape[0]}")
        logger.info(f"  Time steps per sample: {data.shape[1]}")
        logger.info(f"  Total data points: {data.shape[0] * data.shape[1]:,}")
        
        logger.info(f"\nData Type: {data.dtype}")
        logger.info(f"Data Size: {data.nbytes / (1024**2):.2f} MB")
        
        logger.info(f"\nValue Statistics:")
        logger.info(f"  Mean: {np.mean(data):.4f}")
        logger.info(f"  Std:  {np.std(data):.4f}")
        logger.info(f"  Min:  {np.min(data):.4f}")
        logger.info(f"  Max:  {np.max(data):.4f}")
        
        logger.info(f"\nData Quality:")
        logger.info(f"  NaN count: {np.isnan(data).sum()}")
        logger.info(f"  Inf count: {np.isinf(data).sum()}")
        logger.info(f"  Valid samples: {data.shape[0]}")
        
        # Train/test split estimation
        train_size = int(data.shape[0] * 0.8)
        test_size = data.shape[0] - train_size
        logger.info(f"\nTrain/Test Split (80/20):")
        logger.info(f"  Training: {train_size:,} samples")
        logger.info(f"  Testing:  {test_size:,} samples")
        
        # Memory requirements estimation
        logger.info(f"\nEstimated Memory Requirements:")
        embeddings_size = data.shape[0] * 64 * 4 / (1024**2)  # float32
        logger.info(f"  Embeddings (N x 64): {embeddings_size:.2f} MB")
        batch_processing = train_size * 512 * 4 / (1024**2)
        logger.info(f"  Single batch (80K): {batch_processing / 100:.2f} MB")
    
    @staticmethod
    def estimate_runtime():
        """Estimate runtime"""
        
        logger.info("\n" + "="*80)
        logger.info("ESTIMATED RUNTIME")
        logger.info("="*80)
        
        logger.info("\nBased on typical hardware (CPU):")
        
        phases = {
            'Feature Extraction': (1, 3, 'minutes'),
            'Data Preparation': (0.5, 1, 'minutes'),
            'Deep Learning Training (6 models x 50 epochs)': (8, 15, 'minutes'),
            'Classical ML Training': (0.5, 1, 'minutes'),
            'Evaluation & Metrics': (1, 2, 'minutes'),
            'Visualization & Analysis': (1, 2, 'minutes'),
        }
        
        total_min = 0
        total_max = 0
        
        for phase, (min_time, max_time, unit) in phases.items():
            logger.info(f"  {phase:.<50} {min_time}-{max_time} {unit}")
            total_min += min_time
            total_max += max_time
        
        logger.info(f"\n  {'TOTAL':.<50} {total_min}-{total_max} minutes")
        
        logger.info("\nWith GPU (CUDA):")
        logger.info(f"  Expected speedup: 5-10x")
        logger.info(f"  Estimated time: {total_min/5:.0f}-{total_max/10:.0f} minutes")
        
        logger.info("\nRecommendations:")
        logger.info("  • Plan for 20-25 minutes on CPU")
        logger.info("  • For faster results, use GPU if available")
        logger.info("  • Can reduce epochs to speed up (50 -> 30 saves ~3 min)")

# ============================================================================
# CONFIGURATION CHECK
# ============================================================================

class ConfigurationCheck:
    """Verify and display configuration"""
    
    @staticmethod
    def display_configuration():
        """Display current configuration"""
        
        logger.info("\n" + "="*80)
        logger.info("CONFIGURATION SETTINGS")
        logger.info("="*80)
        
        config = {
            'Dataset Path': 'data/processed/all_ppg_ssl.npy',
            'Encoder Path': 'models/ssl_encoder_best.pt',
            'Output Directory': 'results/model_comparison',
            'Embedding Dimension': 64,
            'Train/Test Split': '80/20',
            'Random Seed': 42,
            'Batch Size': 32,
            'Epochs': 50,
            'Learning Rate': '0.001 (1e-3)',
            'Device': 'CPU (or CUDA if available)',
            'Models (Total 10)': '6 Deep + 4 Classical',
        }
        
        logger.info("\nPrimary Configuration:")
        for key, value in config.items():
            logger.info(f"  {key:.<35} {value}")
        
        logger.info("\nDeep Learning Models (6):")
        deep_models = [
            'ResNet1D',
            'LSTM',
            'Transformer',
            'GRU',
            'CNN_LSTM',
            'BiLSTM'
        ]
        for i, model in enumerate(deep_models, 1):
            logger.info(f"  {i}. {model}")
        
        logger.info("\nClassical ML Models (4):")
        classical_models = [
            'Decision Tree',
            'KNN',
            'SVM',
            'Naive Bayes'
        ]
        for i, model in enumerate(classical_models, 1):
            logger.info(f"  {i}. {model}")
        
        logger.info("\nEvaluation Metrics:")
        metrics = [
            'Accuracy',
            'Precision (weighted)',
            'Recall (weighted)',
            'F1-Score (weighted)',
            'Confusion Matrix'
        ]
        for metric in metrics:
            logger.info(f"  • {metric}")

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Run all pre-flight checks"""
    
    # Run validation
    validator = PreFlightValidation()
    all_passed = validator.run_all_checks()
    
    # Display statistics
    if all_passed:
        DataStatistics.analyze_dataset()
        DataStatistics.estimate_runtime()
        ConfigurationCheck.display_configuration()
        
        logger.info("\n" + "="*80)
        logger.info("READY TO RUN COMPREHENSIVE MODEL COMPARISON")
        logger.info("="*80)
        logger.info("\nNext steps:")
        logger.info("  1. python comprehensive_model_comparison.py")
        logger.info("  2. python visualize_model_comparison.py")
        logger.info("  3. Review results in results/model_comparison/")
        logger.info("\n" + "="*80)
    else:
        logger.info("\n" + "="*80)
        logger.info("PLEASE FIX ERRORS BEFORE RUNNING")
        logger.info("="*80)

if __name__ == '__main__':
    main()
