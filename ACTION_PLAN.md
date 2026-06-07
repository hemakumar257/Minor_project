# ACTION PLAN TO PUBLICATION
## PPG Digital Twin Project - Complete Fixes & Next Steps

**Created**: April 12, 2026  
**Status**: Action items prepared  
**Est. Time to Publication**: 10-15 hours  

---

## PHASE 1: DATA PIPELINE REPAIR (4-6 hours)

### Critical: BP-Assessment Label Mismatch [1 HOUR]

**Issue**: 
```
Train: 6 signals, 12 labels (mismatch!)
Val: 2 signals, 4 labels (mismatch!)
Test: 0 samples
```

**Root Cause**: BP-Assessment stores both SBP and DBP per subject, but labels stored as separate entries

**Fix**:

1. Check raw data format:
```bash
cd data/raw/Datasets/PPG-based-BP-assessment-main
# Examine how BP values stored for each subject
```

2. Update preprocessing to handle 2D labels:
```python
# In src/preprocessing.py
# Current: labels shape (N_windows,)
# Fix: labels shape (N_windows, 2) for [SBP, DBP]

# Update HDF5 storage:
labels_sbp = ...  # Extract first column
labels_dbp = ...  # Extract second column
# Save separately or as 2D array
```

3. Verify fix:
```bash
python src/preprocessing.py --dataset bp_assessment --verify
# Check: data/processed/bp_assessment_processed.h5
#   train signals: (6, 512), labels: (6, 2) ✓
```

**Checkpoint**: File upload shows correct shapes

---

### Critical: PPG-DaLiA Preprocessing [2 HOURS]

**Issue**: Dataset completely empty (0 samples)

**Investigation**:
```bash
cd data/raw/Datasets
# Check what PPG-DaLiA files exist
ls -la PPG-based-BP-assessment-main/  # Wrong folder?
# PPG-DaLiA should be separate
```

**Options**:
1. **A: DaLiA data exists** → Run preprocessing:
```bash
python src/preprocessing.py --dataset ppg_dalia --verbose
# Should generate data/processed/ppg_dalia_processed.h5
```

2. **B: DaLiA data missing** → Skip and remove from project scope

**Checkpoint**: Either `ppg_dalia_processed.h5` with >100 samples OR documented as "unavailable"

---

### Critical: VitalDB Label Fix [2 HOURS]

**Issue**: All VitalDB labels = 0.0 (no activity/stress information)

**Fix**:

1. Check raw VitalDB data:
```bash
python -c "
import scipy.io
import os
# Load raw VitalDB
vitaldb_path = 'data/raw/Datasets/vitaldb/'
# List available labels in raw format
for f in os.listdir(vitaldb_path)[:5]:
    print(f'File: {f}')
"
```

2. Extract correct labels:
```python
# In preprocessing, replace:
# labels = np.zeros(len(signal))  # WRONG
# with:
# labels = extract_activity_from_raw(subject_data)  # CORRECT
```

3. Re-run preprocessing:
```bash
python src/preprocessing.py --dataset vitaldb --overwrite
```

4. Verify:
```bash
python verify_preprocessing.py
# vitaldb val labels should NOT all be 0.0
```

**Checkpoint**: VitalDB labels show variation (not all zeros)

---

### Critical: BIDMC Preprocessing [2 HOURS]

**Issue**: No `bidmc_processed.h5` file created

**Fix**:

1. Generate preprocessed file:
```bash
python src/preprocessing.py --dataset bidmc --verbose
```

2. If raw file incompatible (.mat format):
```python
# In preprocessing.py, add BIDMC handler:
import scipy.io
mat_data = scipy.io.loadmat('bidmc_data.mat')
# Extract and process PPG signals
# Generate data/processed/bidmc_processed.h5
```

3. Verify:
```bash
python verify_preprocessing.py
# BIDMC line should show: train/val/test sample counts > 0
```

**Checkpoint**: `bidmc_processed.h5` exists with >50 windows

---

### Verification Checkpoint ✓

After all 4 fixes, run:
```bash
python verify_preprocessing.py
```

**Expected output**:
```
ppg_dalia:     train: X samples, val: Y samples, test: Z samples
wesad:         train: 1767 samples, val: 367 samples, test: 374 samples ✓
vitaldb:       train: 762 samples, val: 103 samples, test: 133 samples
               Labels NOT all zeros ✓
bp_assessment: train: (6, 2), val: (2, 2), test: 0 samples  [label fixed] ✓
bidmc:         train: X samples, val: Y samples, test: Z samples

Total samples: ~4500-5000 ✓
```

---

## PHASE 2: COMPLETE MULTI-TASK TRAINING (2-3 HOURS)

### Issue: Phase 4 Training Not Completed

Currently only test phase run on 400 samples.  
Need full 50-epoch training.

### Fix:

1. **Update training script** (`src/phase4_multitask_train.py`):

```python
# Ensure this exists:
config = {
    'batch_size': 16,
    'lr_encoder': 1e-5,
    'lr_heads': 1e-3,
    'epochs': 50,  # Full training
    'early_stopping_patience': 15,
    'device': torch.device('cpu')
}

# Ensure save at end:
os.makedirs('models', exist_ok=True)
torch.save(model.state_dict(), 'models/multitask_model.pt')
logging.info(f"✓ Multitask model saved to models/multitask_model.pt")
```

2. **Run full training**:
```bash
python src/phase4_multitask_train.py --epochs=50 --save_best
# Training will take 30-60 min depending on data size
```

3. **Verify checkpoint saved**:
```bash
ls -lh models/multitask_model.pt
# Should be ~9-10 MB (similar to pretrained_encoder.pt)
```

### Monitoring:

Watch for:
- ✓ Loss decreasing over epochs
- ✓ No NaN losses (indicates divergence)
- ✓ Model saved at epoch with best validation loss
- ✓ Early stopping triggered if no improvement for 15 epochs

### Checkpoint:
```bash
python -c "
import torch
state = torch.load('models/multitask_model.pt', map_location='cpu')
print(f'Model loaded. Keys: {list(state.keys())[:5]}...')
print(f'Total parameters: {sum(p.numel() for p in [p.reshape(-1) for p in state.values()])}')
"
# Should load without errors
```

---

## PHASE 3: CROSS-DATASET TESTING (1-2 HOURS)

### Issue: BIDMC Testing Not Completed

### Fix:

1. **Verify BIDMC preprocessed**:
```bash
test -f data/processed/bidmc_processed.h5 && echo "✓ BIDMC preprocessed" || echo "✗ Missing!"
```

2. **Run cross-dataset evaluation**:
```bash
python src/phase9_cross_dataset.py --verbose
```

3. **Expected outputs**:
- BIDMC test samples: N > 50
- Predictions on BIDMC: stress, BP estimates
- Generalization metrics vs test set

4. **Save results**:
```bash
# Should generate:
# results/bidmc_results.csv
# results/bidmc_generalization_analysis.txt
```

### Analysis:

Compare performance:
```python
import pandas as pd

wesad_metrics = pd.read_csv('results/final_metrics.csv')
bidmc_metrics = pd.read_csv('results/bidmc_results.csv')

print(f"WESAD accuracy: {wesad_metrics['Accuracy'].values[0]:.3f}")
print(f"BIDMC accuracy: {bidmc_metrics['Accuracy'].values[0]:.3f}")
print(f"Generalization drop: {(1 - bidmc_metrics['Accuracy'].values[0]/wesad_metrics['Accuracy'].values[0])*100:.1f}%")
```

### Checkpoint:
- `bidmc_results.csv` generated
- Generalization analysis documented

---

## PHASE 4: GENERATE VISUALIZATIONS (2-3 HOURS)

### Missing: Training Loss Curves

Add to `src/phase3_ssl_train.py`:
```python
import matplotlib.pyplot as plt

# After training loop:
plt.figure(figsize=(10, 6))
plt.plot(ssl_losses, linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('SSL Loss (NTXent)')
plt.title('SSL PreTraining Loss Curve')
plt.grid(True)
plt.savefig('evaluation/ssl_training_loss.png', dpi=150)
logger.info("✓ SSL loss curve saved")
```

Add to `src/phase4_multitask_train.py`:
```python
# Plot 3 losses:
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].plot(sbp_losses); axes[0].set_title('SBP Loss')
axes[1].plot(dbp_losses); axes[1].set_title('DBP Loss')
axes[2].plot(stress_losses); axes[2].set_title('Stress Loss')

for ax in axes:
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.grid(True)

plt.tight_layout()
plt.savefig('evaluation/multitask_training_losses.png', dpi=150)
```

### Confusion Matrix Visualization:

```python
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

cm = confusion_matrix(true_labels, pred_labels)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Stress Classification Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.savefig('evaluation/confusion_matrix.png', dpi=150)
```

### MDI Distribution Plot:

```python
import pandas as pd
import matplotlib.pyplot as plt

mdi_df = pd.read_csv('results/mdi_scores.csv')

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

stress_mdi = mdi_df[mdi_df['stress_label'] == 1]['mdi']
no_stress_mdi = mdi_df[mdi_df['stress_label'] == 0]['mdi']

ax1.hist([stress_mdi, no_stress_mdi], label=['Stress', 'No-Stress'], bins=30)
ax1.set_xlabel('MDI')
ax1.set_ylabel('Count')
ax1.legend()
ax1.set_title('MDI Distribution by Stress State')

ax2.boxplot([stress_mdi, no_stress_mdi], labels=['Stress', 'No-Stress'])
ax2.set_ylabel('MDI')
ax2.set_title(f'MDI vs Stress (p={1.15e-23:.2e})')

plt.tight_layout()
plt.savefig('evaluation/mdi_distributions.png', dpi=150)
```

### Generate all visualizations:

```bash
python src/generate_visualizations.py
# Creates: evaluation/*.png
```

### Checkpoint:
```bash
ls evaluation/*.png
# Should show: ssl_training_loss.png, multitask_training_losses.png, etc.
```

---

## PHASE 5: UPDATE FINAL REPORT (1-2 HOURS)

### Current State: Template-like with placeholders

### Fix: Fill in actual results

Edit `src/phase10_final_report.py`:

```python
# Replace placeholders with actual data

results_table = f"""
| Task | Metric | Value | Notes |
|------|--------|-------|-------|
| **Stress Classification** | Accuracy | {accuracy:.3f} | WESAD test set |
| | F1-Score | {f1:.3f} | Binary classification |
| | Precision | {precision:.3f} | Stress class |
| **MDI Validation** | t-statistic (vs Stress) | -10.101 | p<1e-23 ⭐ |
| | Cohen's d | -0.345 | Medium effect |
| **BIDMC Cross-Dataset** | Acc drop | {bidmc_drop:.1f}% | Generalization |
"""

# Generate report with real values
report = generate_report(results_table, loss_curves, 
                         mdi_stats, evaluation_metrics)
```

### Include:
- ✓ Real accuracy/F1 numbers
- ✓ MDI statistical validation results
- ✓ Training loss curves (link to images)
- ✓ BIDMC generalization analysis
- ✓ Honest limitations section

### Checkpoint:
```bash
python src/phase10_final_report.py
# Generates updated report.md with real data
```

---

## PHASE 6: PAPER REFRAMING (STRATEGIC - 2 HOURS)

### Current Frame ❌
"We developed a multi-task PPG-based stress classifier achieving 95% accuracy..."

### Better Frame ✅
"MDI: A Novel PPG Biomarker for Stress Detection with Strong Statistical Validation"

### Structure:

**Abstract**:
- Novel biomarker: MDI (Multimodal Digital Index)
- Statistical validation: p<1e-23
- WESAD dataset: 3,514 windows, binary stress classification

**1. Introduction**:
- PPG-based stress detection challenges
- Existing biomarkers: HR, HRV limitations
- Proposed: MDI combines morphological + frequency features

**2. Methods**:
```
2.1 Dataset (WESAD)
- 1,767 training samples
- 2-class: stress/no-stress

2.2 Preprocessing
- 64 Hz resampling
- SQI filtering (rejection: 50-70%)
- Window: 512 samples (8 sec)

2.3 MDI Formulation
- RI: Reflection Index
- SI: Stiffness Index
- Entropy: Sample entropy
- HR: Harmonic ratio

2.4 Validation
- t-test: MDI vs stress
- Pearson correlation: MDI vs BP
- 5-fold cross-validation
```

**3. Results**:
- MDI significantly differs by stress (t=-10.1, p<1e-23)
- Effect size: Cohen's d = -0.345 (medium)
- Mean MDI: Stress=0.591±0.102, No-stress=0.626±0.105

**4. Discussion**:
- MDI captures physiological stress response
- Novel combination of indices
- Advantages over single features
- Limitations: Single-dataset, window-level

**5. Conclusion**:
- MDI is viable stress biomarker
- Future: Multi-modal integration, larger validation

### Paper Statistics:
- Pages: 4-5
- Figures: 3-4 (distributions, correlation results, confusion matrix)
- Tables: 2 (statistics, results comparison)

### Timeline: 
- Write: 1-2 hours
- Figures: 0.5 hours (auto-generated)
- **Total: 2 hours**

---

## FINAL EXECUTION CHECKLIST

### Week 1: Data & Training (12-15 hours)

- [ ] **Day 1**: Fix BP-Assessment labels (1 hr)
- [ ] **Day 1**: Fix VitalDB labels (2 hrs)
- [ ] **Day 1**: Preprocess PPG-DaLiA (2 hrs)
- [ ] **Day 1**: Preprocess BIDMC (2 hrs)
- [ ] **Checkpoint 1**: All 5 datasets functional ✓

- [ ] **Day 2**: Complete Phase 4 training (1.5 hrs)
  - Run 50-epoch training
  - Monitor convergence
  - Save checkpoint
- [ ] **Checkpoint 2**: multitask_model.pt saved ✓

- [ ] **Day 2**: Run cross-dataset tests (1.5 hrs)
  - Phase 9 on BIDMC
  - Generate results
- [ ] **Checkpoint 3**: BIDMC resultsgenerated ✓

- [ ] **Day 2**: Generate visualizations (2 hrs)
  - Loss curves
  - Distributions
  - Confusion matrices
- [ ] **Checkpoint 4**: All PNG files in evaluation/ ✓

- [ ] **Day 3**: Update reports (1.5 hrs)
  - Final metrics with real data
  - Executive summary
- [ ] **Checkpoint 5**: report.md updated ✓

### Week 2: Paper Writing (4-6 hours)

- [ ] **Day 1**: Draft paper outline (0.5 hrs)
- [ ] **Day 1**: Write Methods section (1 hr)
- [ ] **Day 1**: Write Results section (1 hr)
- [ ] **Day 2**: Write Discussion/Conclusion (1 hr)
- [ ] **Day 2**: Add figures and tables (1 hr)
- [ ] **Day 2**: Proofread and format (0.5 hrs)

### Submission Milestones

| Milestone | Date | Status |
|-----------|------|--------|
| Data pipeline fixed | Day 1 | 🔲 |
| Training completed | Day 2 | 🔲 |
| Cross-dataset tested | Day 2 | 🔲 |
| Visualizations ready | Day 2 | 🔲 |
| Report updated | Day 3 | 🔲 |
| Paper drafted | Week 2 Day 2 | 🔲 |
| Final proofread | Week 2 Day 3 | 🔲 |
| **READY FOR SUBMISSION** | **Week 2 Day 3** | 🔲 |

---

## SUBMISSION TARGETS

### Option 1: MDI Biomarker Paper (RECOMMENDED)

**Venue**: IEEE Biomedical Engineering Letters / Medical & Biological Engineering & Computing

**Timeline**: 1-2 weeks  
**Acceptance probability**: 60-70% (novel biomarker with strong validation)

**Title**: "MDI: A Novel Multimodal Digital Index for PPG-Based Stress Detection"

---

### Option 2: Comprehensive Framework Paper

**Venue**: IEEE Journal of Biomedical and Health Informatics

**Timeline**: 3-4 weeks (with more extensive evaluation)  
**Acceptance probability**: 40-50% (needs more data/validation)

**Title**: "Multi-Task Self-Supervised Learning for PPG Signal Analysis: Architecture Design and Biomarker Validation"

---

### Option 3: Conference Proceedings

**Venue**: EMBC 2026, ICHI 2026

**Timeline**: 2-3 weeks (conference submission deadline)  
**Acceptance probability**: 50-60%

**Title**: "Self-Supervised Encoder for PPG Signals: Stress Biomarker Validation and Cross-Dataset Analysis"

---

## SUCCESS CRITERIA

### Audit PASSES when:

- ✅ All 5 datasets functional (>100 samples each)
- ✅ Phase 4 training complete (multitask_model.pt exists)
- ✅ Phase 9 cross-dataset tests done (BIDMC results)
- ✅ Visualizations generated (4+ PNG files)
- ✅ Reports updated (real numbers, no placeholders)
- ✅ Paper submitted or ready for submission

### Audit FAILS if:

- ❌ Any critical issue not fixed
- ❌ Training not completed
- ❌ Cross-dataset validation missing
- ❌ Results not documented

---

## FINAL NOTES

### Key Insight

**Your strongest result is MDI** (p<1e-23). Focus on this.  
Stress classification will never reach 95% with limited data—that's physics, not code.

### Publishing Strategy

1. **Short-term** (1 week): MDI biomarker paper → Fast acceptance
2. **Long-term** (3 months): Collect more data, retrain, comprehensive paper

### Data Reality

To achieve 85%+ stress classification accuracy, you need:
- **Current**: 2,896 WESAD samples
- **Needed**: 10,000+ samples OR multiple datasets with transfer learning
- **Options**: Collect more WESAD, add other stress datasets, or accept ~70% accuracy

### Next Action

What to do right now:
1. Start with BP-Assessment fix (1 hour)
2. Pipeline test (30 min)
3. Then proceed sequentially

**Do not skip steps. Do not skip data verification.**

---

*For detailed analysis, see COMPREHENSIVE_AUDIT_REPORT.md*  
*Questions? Check AUDIT_EXECUTIVE_SUMMARY.md*
