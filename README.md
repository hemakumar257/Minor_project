# Self-Supervised Learning (SSL) Framework for PPG Signal Analysis

Self-Supervised Learning (SSL) Framework for PPG Signal Analysis using Multi-Domain Wearable, Clinical, and Synthetic Datasets with MDI-Based Physiological Biomarker Extraction and Comparative Model Evaluation.

## 📁 Project Structure

This project is organized to support scalable, reproducible machine learning research on PPG signals.

### 📊 Data Management (`data/`)
- **`raw/`**: Contains original datasets (VitalDB, WESAD, BIDMC, etc.). All raw, immutable data belongs here.
- **`processed/`**: Stores cleaned, resampled, and segmented signals (as `.npy` or `.h5` files). 
- **`labels/`**: Stores ground truth labels synchronized with the processed windows.

### 🧠 Core Logic (`src/`)
- **`preprocessing.py`**: Handles signal cleaning (filtering), resampling to 64Hz, and windowing.
- **`dataset_loader.py`**: Provides the PyTorch `PPGDataset` class for flexible window-based loading.
- **`model.py`**: Defines the shared **CNN + Transformer** encoder and task-specific heads (SSL, Regression, Classification).
- **`train.py`**: Orchestrates the training loops, multitask loss calculation, and logging.
- **`evaluate.py`**: Contains research metrics (MAE, RMSE for regression; Accuracy, F1 for classification).
- **`utils.py`**: General purpose helpers for logging, config loading, and device management.

### 📁 Research & Assets
- **`models/`**: Storage for `.pth` model checkpoints saved during training.
- **`notebooks/`**: Jupyter notebooks for exploratory data analysis (EDA), feature visualization, and quick prototyping.
- **`training/` & `evaluation/`**: Additional scripts for complex experimental setups.

## ⚙️ Configuration (`config.yaml`)
All project settings are centralized in `config.yaml`. This file controls:
- Signal parameters (Sampling rate, Window size, Overlap).
- Encoder and transformer hyperparameters.
- Paths to all directories.
- Training settings (Batch size, Learning rate, Epochs).

## 🚀 Getting Started

1. **Setup Data**: Place your datasets in `data/raw/` and update paths in `config.yaml`.
2. **Preprocess**: Run `src/preprocessing.py` (once integrated with loaders) to generate processed windows.
3. **Train SSL**: Use `src/train.py` with `task='ssl'` to train the shared encoder.
4. **Finetune**: Fine-tune the model for BP prediction or stress classification using task-specific heads.

---
*Created as part of the research foundation setup.*
