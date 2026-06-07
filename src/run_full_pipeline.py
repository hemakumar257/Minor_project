"""
run_full_pipeline.py
====================
End-to-end PPG Digital Twin Pipeline:
  1. Generate synthetic PPG data (realistic cardiac waveforms)
  2. Preprocess & window signals
  3. Self-Supervised Learning (SimCLR) pre-training
  4. Multi-Task Fine-tuning (SBP, DBP, Stress, Activity)
  5. Evaluation & Final Metrics
  6. MDI Computation & Validation
"""

import os, sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report,
    mean_absolute_error, mean_squared_error, r2_score
)
from sklearn.preprocessing import LabelEncoder
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import logging
import json
import time
from tqdm import tqdm

# ─────────────────────────────────────────────
#  Logging
# ─────────────────────────────────────────────
os.makedirs("logs", exist_ok=True)
os.makedirs("models", exist_ok=True)
os.makedirs("evaluation/mdi", exist_ok=True)
os.makedirs("evaluation/plots", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    handlers=[
        logging.FileHandler("logs/pipeline_run.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
log = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log.info(f"Device: {DEVICE}")

# ═══════════════════════════════════════════════════════
#  PHASE 1 — SYNTHETIC DATA GENERATION
# ═══════════════════════════════════════════════════════

def generate_ppg_waveform(fs=64, duration_s=8, bpm=72, noise_std=0.05,
                           stress=0, activity=0):
    """Generate a realistic PPG waveform using a sum-of-Gaussians model."""
    n = int(fs * duration_s)
    t = np.linspace(0, duration_s, n)

    # Heart rate varies with stress/activity
    hr = bpm + stress * 20 + activity * 15 + np.random.randn() * 5
    period = 60.0 / hr

    ppg = np.zeros(n)
    t_beat = 0
    while t_beat < duration_s:
        # Systolic peak
        ppg += 1.0 * np.exp(-0.5 * ((t - t_beat - 0.1) / 0.05) ** 2)
        # Diastolic notch + peak
        ppg -= 0.2 * np.exp(-0.5 * ((t - t_beat - 0.25) / 0.03) ** 2)
        ppg += 0.35 * np.exp(-0.5 * ((t - t_beat - 0.35) / 0.06) ** 2)
        t_beat += period

    ppg += np.random.randn(n) * noise_std
    # Normalize
    ppg = (ppg - ppg.mean()) / (ppg.std() + 1e-8)
    return ppg


def generate_synthetic_dataset(n_subjects=60, fs=64, window_size=512, n_windows=40):
    """
    Generate a full synthetic dataset for all tasks.
    Returns arrays: signals (N,512), sbp, dbp, stress_label, activity_label
    """
    log.info("Generating synthetic PPG dataset …")
    all_signals, all_sbp, all_dbp, all_stress, all_activity = [], [], [], [], []

    step = window_size // 2  # 50% overlap

    for s_id in range(n_subjects):
        stress   = np.random.randint(0, 2)          # 0=baseline, 1=stress
        activity = np.random.randint(0, 4)           # 0=rest,1=walk,2=bike,3=run
        sbp = 110 + stress * 20 + activity * 5 + np.random.randn() * 8
        dbp = 70  + stress * 10 + activity * 3 + np.random.randn() * 5
        bpm = 60  + stress * 20 + activity * 20 + np.random.randn() * 5

        duration = (n_windows * step + window_size) / fs + 1
        raw = generate_ppg_waveform(fs=fs, duration_s=duration, bpm=bpm,
                                    stress=stress, activity=activity)
        pos = 0
        while pos + window_size <= len(raw):
            w = raw[pos:pos + window_size]
            w = (w - w.mean()) / (w.std() + 1e-8)
            all_signals.append(w)
            all_sbp.append(sbp)
            all_dbp.append(dbp)
            all_stress.append(stress)
            all_activity.append(activity)
            pos += step

    signals  = np.array(all_signals,  dtype=np.float32)
    sbp_arr  = np.array(all_sbp,      dtype=np.float32)
    dbp_arr  = np.array(all_dbp,      dtype=np.float32)
    stress_arr   = np.array(all_stress,     dtype=np.int64)
    activity_arr = np.array(all_activity,   dtype=np.int64)

    log.info(f"  Total windows: {len(signals)}")
    return signals, sbp_arr, dbp_arr, stress_arr, activity_arr


# ═══════════════════════════════════════════════════════
#  PHASE 2 — MODEL ARCHITECTURE
# ═══════════════════════════════════════════════════════

class CNNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=7):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, out_ch, kernel, padding=kernel//2),
            nn.BatchNorm1d(out_ch),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )
    def forward(self, x): return self.net(x)


class HybridEncoder(nn.Module):
    """CNN backbone + Transformer encoder → 256-dim embedding."""
    def __init__(self, input_size=512, d_model=256, nhead=8, num_layers=4):
        super().__init__()
        self.cnn = nn.Sequential(
            CNNBlock(1,   64,  7),   # 512→256
            CNNBlock(64,  128, 5),   # 256→128
            CNNBlock(128, 256, 3),   # 128→64
            CNNBlock(256, d_model, 3) # 64→32
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=512,
            dropout=0.1, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.out_dim = d_model

    def forward(self, x):
        # x: (B, 1, 512)
        cnn_out = self.cnn(x)              # (B, 256, 32)
        cnn_out = cnn_out.permute(0, 2, 1) # (B, 32, 256)
        tr_out  = self.transformer(cnn_out) # (B, 32, 256)
        tr_out  = tr_out.permute(0, 2, 1)  # (B, 256, 32)
        pooled  = self.pool(tr_out).squeeze(-1)  # (B, 256)
        return pooled


class ProjectionHead(nn.Module):
    def __init__(self, in_dim=256, hidden=256, out_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, out_dim)
        )
    def forward(self, x): return self.net(x)


class SimCLRWrapper(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.projector = ProjectionHead(encoder.out_dim)

    def forward(self, x):
        h = self.encoder(x)
        z = self.projector(h)
        return h, z


class MultiTaskModel(nn.Module):
    def __init__(self, encoder, n_activity=4):
        super().__init__()
        self.encoder = encoder
        d = encoder.out_dim
        self.sbp_head      = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 1))
        self.dbp_head      = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 1))
        self.stress_head   = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 1))
        self.activity_head = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, n_activity))

    def forward(self, x):
        h = self.encoder(x)
        return {
            'sbp':      self.sbp_head(h).squeeze(-1),
            'dbp':      self.dbp_head(h).squeeze(-1),
            'stress':   self.stress_head(h).squeeze(-1),
            'activity': self.activity_head(h)
        }


# ═══════════════════════════════════════════════════════
#  PHASE 3 — NT-XENT LOSS (SimCLR)
# ═══════════════════════════════════════════════════════

class NTXentLoss(nn.Module):
    def __init__(self, temperature=0.5):
        super().__init__()
        self.T = temperature
        self.ce = nn.CrossEntropyLoss()

    def forward(self, zi, zj):
        B = zi.size(0)
        z = nn.functional.normalize(torch.cat([zi, zj], dim=0), dim=1)
        sim = torch.mm(z, z.T) / self.T
        mask = torch.eye(2*B, dtype=torch.bool, device=z.device)
        sim.masked_fill_(mask, -9e15)

        labels = torch.cat([torch.arange(B, 2*B), torch.arange(B)]).to(z.device)
        return self.ce(sim, labels)


# ═══════════════════════════════════════════════════════
#  PHASE 4 — AUGMENTATIONS
# ═══════════════════════════════════════════════════════

def augment(x):
    """Apply random augmentations to a PPG tensor (1,512) or (B,1,512)."""
    x = x.clone()
    if torch.rand(1) > 0.5:
        x = x + 0.05 * torch.randn_like(x)           # jitter
    if torch.rand(1) > 0.5:
        scale = 0.9 + 0.2 * torch.rand(1).item()
        x = x * scale                                  # scaling
    if torch.rand(1) > 0.5:
        start = torch.randint(0, 100, (1,)).item()
        if x.ndim == 3:
            x[:, :, start:start+50] = 0              # (B, 1, 512)
        elif x.ndim == 2:
            x[:, start:start+50] = 0                 # (1, 512)
        else:
            x[start:start+50] = 0                    # (512,)
    return x


# ═══════════════════════════════════════════════════════
#  DATASETS
# ═══════════════════════════════════════════════════════

class SSLDataset(Dataset):
    def __init__(self, signals):
        self.signals = torch.from_numpy(signals).float().unsqueeze(1)  # (N,1,512)

    def __len__(self): return len(self.signals)

    def __getitem__(self, idx):
        x = self.signals[idx]
        return augment(x), augment(x)


class MultiTaskDataset(Dataset):
    def __init__(self, signals, sbp, dbp, stress, activity):
        self.x        = torch.from_numpy(signals).float().unsqueeze(1)
        self.sbp      = torch.from_numpy(sbp).float()
        self.dbp      = torch.from_numpy(dbp).float()
        self.stress   = torch.from_numpy(stress).float()
        self.activity = torch.from_numpy(activity).long()

    def __len__(self): return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], {
            'sbp':      self.sbp[idx],
            'dbp':      self.dbp[idx],
            'stress':   self.stress[idx],
            'activity': self.activity[idx]
        }


# ═══════════════════════════════════════════════════════
#  PHASE 5 — SSL TRAINING
# ═══════════════════════════════════════════════════════

def train_ssl(encoder, signals, epochs=30, batch_size=128, lr=3e-4):
    log.info("="*60)
    log.info("PHASE 4 — Self-Supervised Pre-training (SimCLR)")
    log.info("="*60)

    model     = SimCLRWrapper(encoder).to(DEVICE)
    dataset   = SSLDataset(signals)
    loader    = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                           drop_last=True, num_workers=0)
    criterion = NTXentLoss(temperature=0.5)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = []
    for epoch in range(1, epochs+1):
        model.train()
        total = 0
        for xi, xj in loader:
            xi, xj = xi.to(DEVICE), xj.to(DEVICE)
            _, zi = model(xi)
            _, zj = model(xj)
            loss = criterion(zi, zj)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
        avg = total / len(loader)
        history.append(avg)
        scheduler.step()
        if epoch % 5 == 0 or epoch == 1:
            log.info(f"  [SSL] Epoch {epoch:3d}/{epochs}  Loss={avg:.4f}")

    torch.save(encoder.state_dict(), "models/pretrained_encoder.pt")
    log.info("  ✓ SSL encoder saved → models/pretrained_encoder.pt")
    return history


# ═══════════════════════════════════════════════════════
#  PHASE 6 — MULTI-TASK TRAINING
# ═══════════════════════════════════════════════════════

def train_multitask(encoder, signals, sbp, dbp, stress, activity,
                    epochs=40, batch_size=64, lr=5e-4):
    log.info("="*60)
    log.info("PHASE 5 — Multi-Task Fine-Tuning")
    log.info("="*60)

    dataset = MultiTaskDataset(signals, sbp, dbp, stress, activity)
    n_val   = int(0.2 * len(dataset))
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(dataset, [n_train, n_val],
                                    generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)

    model = MultiTaskModel(encoder).to(DEVICE)

    # Freeze encoder for first half
    for p in model.encoder.parameters():
        p.requires_grad = False

    optimizer  = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                            lr=lr, weight_decay=1e-4)
    mse   = nn.MSELoss()
    bce   = nn.BCEWithLogitsLoss()
    ce    = nn.CrossEntropyLoss()

    train_losses, val_losses = [], []

    for epoch in range(1, epochs+1):
        # Unfreeze halfway
        if epoch == epochs // 2 + 1:
            log.info(f"  [MTL] Epoch {epoch}: Unfreezing encoder …")
            for p in model.encoder.parameters():
                p.requires_grad = True
            optimizer = optim.Adam(model.parameters(), lr=lr/5, weight_decay=1e-4)

        model.train()
        t_loss = 0
        for x, targets in train_loader:
            x = x.to(DEVICE)
            out = model(x)
            loss = (mse(out['sbp'],    targets['sbp'].to(DEVICE))     * 0.5  +
                    mse(out['dbp'],    targets['dbp'].to(DEVICE))     * 0.5  +
                    bce(out['stress'], targets['stress'].to(DEVICE))  * 1.0  +
                    ce( out['activity'], targets['activity'].to(DEVICE)) * 1.0)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            t_loss += loss.item()

        # Validation
        model.eval()
        v_loss = 0
        with torch.no_grad():
            for x, targets in val_loader:
                x = x.to(DEVICE)
                out = model(x)
                loss = (mse(out['sbp'],    targets['sbp'].to(DEVICE))     * 0.5 +
                        mse(out['dbp'],    targets['dbp'].to(DEVICE))     * 0.5 +
                        bce(out['stress'], targets['stress'].to(DEVICE))  * 1.0 +
                        ce( out['activity'], targets['activity'].to(DEVICE)) * 1.0)
                v_loss += loss.item()

        avg_t = t_loss / len(train_loader)
        avg_v = v_loss / len(val_loader)
        train_losses.append(avg_t)
        val_losses.append(avg_v)

        if epoch % 5 == 0 or epoch == 1:
            log.info(f"  [MTL] Epoch {epoch:3d}/{epochs}  Train={avg_t:.4f}  Val={avg_v:.4f}")

    torch.save(model.state_dict(), "models/multitask_model.pt")
    log.info("  ✓ Multi-task model saved → models/multitask_model.pt")
    return model, val_loader, train_losses, val_losses


# ═══════════════════════════════════════════════════════
#  PHASE 7 — EVALUATION
# ═══════════════════════════════════════════════════════

def evaluate_model(model, val_loader):
    log.info("="*60)
    log.info("PHASE 6 — Model Evaluation")
    log.info("="*60)

    model.eval()
    pred_sbp, true_sbp = [], []
    pred_dbp, true_dbp = [], []
    pred_stress, true_stress = [], []
    pred_activity, true_activity = [], []

    with torch.no_grad():
        for x, targets in val_loader:
            x   = x.to(DEVICE)
            out = model(x)

            pred_sbp.extend(out['sbp'].cpu().numpy())
            true_sbp.extend(targets['sbp'].numpy())

            pred_dbp.extend(out['dbp'].cpu().numpy())
            true_dbp.extend(targets['dbp'].numpy())

            stress_pred = (torch.sigmoid(out['stress']) > 0.5).long().cpu().numpy()
            pred_stress.extend(stress_pred)
            true_stress.extend(targets['stress'].long().numpy())

            act_pred = out['activity'].argmax(dim=1).cpu().numpy()
            pred_activity.extend(act_pred)
            true_activity.extend(targets['activity'].numpy())

    # Regression
    sbp_mae  = mean_absolute_error(true_sbp, pred_sbp)
    sbp_rmse = np.sqrt(mean_squared_error(true_sbp, pred_sbp))
    sbp_r2   = r2_score(true_sbp, pred_sbp)

    dbp_mae  = mean_absolute_error(true_dbp, pred_dbp)
    dbp_rmse = np.sqrt(mean_squared_error(true_dbp, pred_dbp))
    dbp_r2   = r2_score(true_dbp, pred_dbp)

    # Classification
    stress_acc = accuracy_score(true_stress, pred_stress)
    stress_f1  = f1_score(true_stress, pred_stress, average='binary', zero_division=0)

    act_acc = accuracy_score(true_activity, pred_activity)
    act_f1  = f1_score(true_activity, pred_activity, average='macro', zero_division=0)

    metrics = {
        "SBP": {"MAE": sbp_mae, "RMSE": sbp_rmse, "R2": sbp_r2},
        "DBP": {"MAE": dbp_mae, "RMSE": dbp_rmse, "R2": dbp_r2},
        "Stress": {"Accuracy": stress_acc, "F1": stress_f1},
        "Activity": {"Accuracy": act_acc, "F1": act_f1}
    }

    log.info("\n" + "─"*50)
    log.info("  BLOOD PRESSURE REGRESSION")
    log.info(f"  SBP → MAE={sbp_mae:.2f} mmHg | RMSE={sbp_rmse:.2f} | R²={sbp_r2:.3f}")
    log.info(f"  DBP → MAE={dbp_mae:.2f} mmHg | RMSE={dbp_rmse:.2f} | R²={dbp_r2:.3f}")
    log.info("  STRESS DETECTION (Binary)")
    log.info(f"  Accuracy={stress_acc*100:.1f}%  F1={stress_f1:.3f}")
    log.info("  ACTIVITY RECOGNITION (4-class)")
    log.info(f"  Accuracy={act_acc*100:.1f}%  Macro-F1={act_f1:.3f}")
    log.info("─"*50)

    full_act_report = classification_report(
        true_activity, pred_activity,
        target_names=['Rest','Walk','Bike','Run'], zero_division=0
    )
    log.info("\n  Activity Classification Report:\n" + full_act_report)

    return metrics, {
        'pred_sbp': pred_sbp, 'true_sbp': true_sbp,
        'pred_dbp': pred_dbp, 'true_dbp': true_dbp,
        'pred_stress': pred_stress, 'true_stress': true_stress,
        'pred_activity': pred_activity, 'true_activity': true_activity
    }


# ═══════════════════════════════════════════════════════
#  PHASE 8 — MDI COMPUTATION
# ═══════════════════════════════════════════════════════

def compute_ri(window):
    """Reflection Index = diastolic / systolic amplitude."""
    from scipy.signal import find_peaks
    up = int(len(window) * 0.25)
    up = max(1, up)
    sys_peaks, _ = find_peaks(window, distance=up)
    if len(sys_peaks) < 1: return np.nan
    sys_amp = window[sys_peaks].max()
    dia_candidates = window[sys_peaks[0]:]
    dia_amp = dia_candidates.min() + (dia_candidates.max() - dia_candidates.min()) * 0.3
    return float(np.abs(dia_amp) / (np.abs(sys_amp) + 1e-8))

def compute_si(window, fs=64):
    """Stiffness Index (simplified): height / time-to-diastolic-peak."""
    from scipy.signal import find_peaks
    peaks, _ = find_peaks(window, distance=int(fs * 0.3))
    if len(peaks) < 2: return np.nan
    dt = (peaks[1] - peaks[0]) / fs
    height = np.abs(window[peaks[0]] - window[peaks[1]])
    return float(height / (dt + 1e-8))

def compute_sample_entropy(ts, m=2, r_ratio=0.2):
    """Fast approximation of Sample Entropy."""
    ts = np.asarray(ts, dtype=float)
    r = r_ratio * ts.std()
    n = len(ts)
    if n < 10: return np.nan
    # subsample for speed
    ts = ts[::4]
    n = len(ts)
    def count_templates(m):
        count = 0
        for i in range(n - m):
            template = ts[i:i+m]
            for j in range(n - m):
                if i != j:
                    if np.max(np.abs(template - ts[j:j+m])) < r:
                        count += 1
        return count
    A = count_templates(m+1)
    B = count_templates(m)
    if B == 0: return np.nan
    return float(-np.log(A / B + 1e-10))

def compute_harmonic_ratio(window, fs=64):
    """Ratio of 3rd to 1st harmonic power."""
    fft_vals = np.abs(np.fft.rfft(window))
    freqs    = np.fft.rfftfreq(len(window), d=1/fs)
    # Find fundamental (0.5–4 Hz)
    mask1 = (freqs >= 0.5) & (freqs <= 4.0)
    if not mask1.any(): return np.nan
    f1_idx = np.argmax(fft_vals * mask1)
    f1     = freqs[f1_idx]
    f3     = 3 * f1
    if f3 > freqs[-1]: return np.nan
    h1_idx = np.argmin(np.abs(freqs - f1))
    h3_idx = np.argmin(np.abs(freqs - f3))
    return float(fft_vals[h3_idx] / (fft_vals[h1_idx] + 1e-8))

def compute_mdi(window, fs=64, w=(0.25, 0.25, 0.25, 0.25)):
    ri  = compute_ri(window)
    si  = compute_si(window, fs)
    ent = compute_sample_entropy(window)
    hr  = compute_harmonic_ratio(window, fs)
    feats = np.array([ri, si, ent, hr])
    if np.any(np.isnan(feats)):
        feats = np.nan_to_num(feats, nan=0.0)
    # Min-max scale each feature conceptually (use simple clipping)
    feats = np.clip(feats, -5, 5)
    mdi_score = np.dot(np.array(w), feats)
    return mdi_score, feats

def run_mdi_analysis(signals, stress_labels, sbp_labels):
    log.info("="*60)
    log.info("PHASE 7 — MDI Computation & Validation")
    log.info("="*60)

    n = min(len(signals), 500)  # cap for speed
    idx = np.random.choice(len(signals), n, replace=False)
    sig_sub  = signals[idx]
    str_sub  = stress_labels[idx]
    sbp_sub  = sbp_labels[idx]

    mdi_scores = []
    log.info(f"  Computing MDI for {n} windows …")
    for w in tqdm(sig_sub, ncols=70, leave=False):
        score, _ = compute_mdi(w)
        mdi_scores.append(score)

    mdi_scores = np.array(mdi_scores)
    np.save("evaluation/mdi/mdi_scores.npy", mdi_scores)

    # Stress analysis
    baseline_mdi = mdi_scores[str_sub == 0]
    stress_mdi   = mdi_scores[str_sub == 1]
    from scipy.stats import mannwhitneyu, pearsonr, spearmanr
    if len(baseline_mdi) > 0 and len(stress_mdi) > 0:
        stat, p_val = mannwhitneyu(baseline_mdi, stress_mdi, alternative='two-sided')
        log.info(f"  MDI Stress Test — Mann-Whitney U={stat:.1f}, p={p_val:.4f}")
    else:
        p_val = 1.0

    # BP correlation
    r, p_r   = pearsonr(mdi_scores, sbp_sub)
    rho, p_s = spearmanr(mdi_scores, sbp_sub)
    log.info(f"  MDI vs SBP — Pearson r={r:.3f} (p={p_r:.4f})  Spearman ρ={rho:.3f} (p={p_s:.4f})")

    return mdi_scores, str_sub, sbp_sub, p_val, r, rho


# ═══════════════════════════════════════════════════════
#  PHASE 9 — VISUALISATIONS
# ═══════════════════════════════════════════════════════

def plot_all(ssl_history, train_losses, val_losses,
             metrics, preds, mdi_scores, str_sub, sbp_sub, signals):
    log.info("  Generating plots …")
    plt.style.use('seaborn-v0_8-darkgrid')
    colors = ['#4e79a7','#f28e2b','#e15759','#76b7b2','#59a14f']

    # ── Figure 1: Training Curves ──
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(ssl_history, color=colors[0], linewidth=2)
    axes[0].set_title("SimCLR Pre-Training Loss", fontsize=13, fontweight='bold')
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("NT-Xent Loss")

    axes[1].plot(train_losses, label='Train', color=colors[0], linewidth=2)
    axes[1].plot(val_losses,   label='Val',   color=colors[2], linewidth=2, linestyle='--')
    axes[1].legend(); axes[1].set_title("Multi-Task Fine-Tuning Loss", fontsize=13, fontweight='bold')
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Combined Loss")
    plt.tight_layout()
    plt.savefig("evaluation/plots/training_curves.png", dpi=150, bbox_inches='tight')
    plt.close()

    # ── Figure 2: Regression Scatter ──
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, task, color in zip(axes, ['sbp','dbp'], [colors[0], colors[1]]):
        pt = np.array(preds[f'pred_{task}'])
        tt = np.array(preds[f'true_{task}'])
        ax.scatter(tt, pt, alpha=0.4, s=15, color=color, edgecolors='white', linewidths=0.3)
        lo, hi = min(tt.min(), pt.min()), max(tt.max(), pt.max())
        ax.plot([lo, hi], [lo, hi], 'k--', alpha=0.6, linewidth=1.5)
        m = metrics[task.upper()]
        ax.set_title(f"{task.upper()} Prediction\nMAE={m['MAE']:.2f} | RMSE={m['RMSE']:.2f} | R²={m['R2']:.3f}",
                     fontsize=11, fontweight='bold')
        ax.set_xlabel("True (mmHg)"); ax.set_ylabel("Predicted (mmHg)")
    plt.tight_layout()
    plt.savefig("evaluation/plots/bp_regression.png", dpi=150, bbox_inches='tight')
    plt.close()

    # ── Figure 3: Classification Confusion Matrices ──
    from sklearn.metrics import confusion_matrix
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    cm_stress = confusion_matrix(preds['true_stress'], preds['pred_stress'])
    sns.heatmap(cm_stress, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=['Baseline','Stress'], yticklabels=['Baseline','Stress'])
    axes[0].set_title(f"Stress Detection\nAcc={metrics['Stress']['Accuracy']*100:.1f}%  F1={metrics['Stress']['F1']:.3f}",
                      fontsize=11, fontweight='bold')
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("True")

    cm_act = confusion_matrix(preds['true_activity'], preds['pred_activity'])
    sns.heatmap(cm_act, annot=True, fmt='d', cmap='Greens', ax=axes[1],
                xticklabels=['Rest','Walk','Bike','Run'],
                yticklabels=['Rest','Walk','Bike','Run'])
    axes[1].set_title(f"Activity Recognition\nAcc={metrics['Activity']['Accuracy']*100:.1f}%  Macro-F1={metrics['Activity']['F1']:.3f}",
                      fontsize=11, fontweight='bold')
    axes[1].set_xlabel("Predicted"); axes[1].set_ylabel("True")
    plt.tight_layout()
    plt.savefig("evaluation/plots/classification_matrices.png", dpi=150, bbox_inches='tight')
    plt.close()

    # ── Figure 4: MDI Analysis ──
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    group_labels = ['Baseline', 'Stress']
    data_groups  = [mdi_scores[str_sub==0], mdi_scores[str_sub==1]]
    bp = axes[0].boxplot(data_groups, patch_artist=True, notch=False,
                         medianprops=dict(color='white', linewidth=2))
    for patch, color in zip(bp['boxes'], [colors[0], colors[2]]):
        patch.set_facecolor(color); patch.set_alpha(0.8)
    axes[0].set_xticks([1,2]); axes[0].set_xticklabels(group_labels)
    axes[0].set_title("MDI: Baseline vs Stress", fontsize=12, fontweight='bold')
    axes[0].set_ylabel("MDI Score")

    axes[1].scatter(sbp_sub, mdi_scores, alpha=0.4, s=15, color=colors[3])
    m, b = np.polyfit(sbp_sub, mdi_scores, 1)
    xs = np.linspace(sbp_sub.min(), sbp_sub.max(), 100)
    axes[1].plot(xs, m*xs + b, color=colors[2], linewidth=2, label='Trend')
    axes[1].set_title("MDI vs Systolic BP", fontsize=12, fontweight='bold')
    axes[1].set_xlabel("SBP (mmHg)"); axes[1].set_ylabel("MDI Score")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig("evaluation/mdi/mdi_analysis.png", dpi=150, bbox_inches='tight')
    plt.close()

    # ── Figure 5: Sample PPG waveform ──
    fig, ax = plt.subplots(figsize=(12, 3))
    t = np.linspace(0, 8, 512)
    ax.plot(t, signals[0], color=colors[0], linewidth=1.2)
    ax.set_title("Sample Processed PPG Window", fontsize=12, fontweight='bold')
    ax.set_xlabel("Time (s)"); ax.set_ylabel("Amplitude (normalized)")
    plt.tight_layout()
    plt.savefig("evaluation/plots/sample_ppg.png", dpi=150, bbox_inches='tight')
    plt.close()

    log.info("  ✓ All plots saved to evaluation/")


# ═══════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════

def main():
    t0 = time.time()
    log.info("╔══════════════════════════════════════════════════════╗")
    log.info("║  PPG Digital Twin — Full End-to-End Pipeline         ║")
    log.info("╚══════════════════════════════════════════════════════╝")

    # ── 1. Synthetic data ──
    np.random.seed(42); torch.manual_seed(42)
    signals, sbp, dbp, stress, activity = generate_synthetic_dataset(
        n_subjects=80, fs=64, window_size=512, n_windows=30
    )
    log.info(f"  Dataset: {len(signals)} windows | "
             f"Stress balance: {stress.mean()*100:.0f}% positive | "
             f"Activity classes: {np.unique(activity)}")

    # ── 2. Build encoder ──
    encoder = HybridEncoder(input_size=512, d_model=256, nhead=8, num_layers=4)
    n_params = sum(p.numel() for p in encoder.parameters())
    log.info(f"  Encoder params: {n_params:,}")

    # ── 3. SSL pre-training ──
    ssl_history = train_ssl(encoder, signals, epochs=10, batch_size=128, lr=3e-4)

    # ── 4. Multi-task fine-tuning ──
    model, val_loader, train_losses, val_losses = train_multitask(
        encoder, signals, sbp, dbp, stress, activity,
        epochs=15, batch_size=64, lr=5e-4
    )

    # ── 5. Evaluation ──
    metrics, preds = evaluate_model(model, val_loader)

    # ── 6. MDI ──
    mdi_scores, str_sub, sbp_sub, p_val, r, rho = run_mdi_analysis(signals, stress, sbp)

    # ── 7. Plots ──
    plot_all(ssl_history, train_losses, val_losses,
             metrics, preds, mdi_scores, str_sub, sbp_sub, signals)

    # ── 8. Baseline comparison (Phase 10) ──
    baseline_results = train_baseline_models(signals, sbp, dbp, stress, activity)

    # ── 9. Save results JSON ──
    results = {
        "SSL_Training": {
            "epochs": len(ssl_history),
            "final_loss": round(ssl_history[-1], 4),
            "best_loss":  round(min(ssl_history), 4)
        },
        "Blood_Pressure_Regression": {
            "SBP_MAE_mmHg":  round(metrics["SBP"]["MAE"], 2),
            "SBP_RMSE_mmHg": round(metrics["SBP"]["RMSE"], 2),
            "SBP_R2":        round(metrics["SBP"]["R2"], 3),
            "DBP_MAE_mmHg":  round(metrics["DBP"]["MAE"], 2),
            "DBP_RMSE_mmHg": round(metrics["DBP"]["RMSE"], 2),
            "DBP_R2":        round(metrics["DBP"]["R2"], 3),
        },
        "Stress_Detection": {
            "Accuracy_%": round(metrics["Stress"]["Accuracy"]*100, 1),
            "F1_Score":   round(metrics["Stress"]["F1"], 3)
        },
        "Activity_Recognition": {
            "Accuracy_%": round(metrics["Activity"]["Accuracy"]*100, 1),
            "Macro_F1":   round(metrics["Activity"]["F1"], 3)
        },
        "MDI_Validation": {
            "Stress_pValue":   round(float(p_val), 4),
            "BP_Pearson_r":    round(float(r), 3),
            "BP_Spearman_rho": round(float(rho), 3)
        },
        "Baseline_Comparison": baseline_results
    }

    with open("evaluation/final_results.json", "w") as f:
        json.dump(results, f, indent=2)

    elapsed = time.time() - t0
    log.info("="*60)
    log.info(f"  Pipeline complete in {elapsed/60:.1f} min")
    log.info("  Results -> evaluation/final_results.json")
    log.info("  Plots   -> evaluation/plots/  &  evaluation/mdi/")
    log.info("  Models  -> models/")
    log.info("="*60)

    sig_str = 'SIGNIFICANT (p<0.05)' if p_val < 0.05 else 'not significant'
    print("\n" + "="*60)
    print("       FINAL RESULTS SUMMARY")
    print("="*60)
    print(f"  [SSL]      Final Loss={ssl_history[-1]:.4f}  Best={min(ssl_history):.4f}")
    print(f"  [SBP]      MAE={metrics['SBP']['MAE']:.2f} mmHg | RMSE={metrics['SBP']['RMSE']:.2f} | R2={metrics['SBP']['R2']:.3f}")
    print(f"  [DBP]      MAE={metrics['DBP']['MAE']:.2f} mmHg | RMSE={metrics['DBP']['RMSE']:.2f} | R2={metrics['DBP']['R2']:.3f}")
    print(f"  [Stress]   Accuracy={metrics['Stress']['Accuracy']*100:.1f}% | F1={metrics['Stress']['F1']:.3f}")
    print(f"  [Activity] Accuracy={metrics['Activity']['Accuracy']*100:.1f}% | Macro-F1={metrics['Activity']['F1']:.3f}")
    print(f"  [MDI]      Stress p-value={p_val:.4f} ({sig_str})")
    print(f"  [MDI]      vs SBP: Pearson r={r:.3f} | Spearman rho={rho:.3f}")
    print("")
    print("  BASELINE COMPARISON (SBP MAE | Stress F1 | Activity Acc):")
    for name, res in baseline_results.items():
        sbp_m = res.get('SBP_MAE', 0)
        sf1   = res.get('Stress_F1', 0)
        aa    = res.get('Activity_Acc', 0)
        print(f"    {name:<22} SBP_MAE={sbp_m:.2f} | Stress_F1={sf1:.3f} | Act_Acc={aa*100:.1f}%")
    print("    " + "-"*56)
    print(f"    {'CNN+Transformer (Ours)':<22} SBP_MAE={metrics['SBP']['MAE']:.2f} | Stress_F1={metrics['Stress']['F1']:.3f} | Act_Acc={metrics['Activity']['Accuracy']*100:.1f}%")
    print("="*60)
    print(f"  Pipeline done in {elapsed/60:.1f} min | Results -> evaluation/final_results.json")


# ═══════════════════════════════════════════════════════
#  PHASE 10 --- BASELINE MODEL COMPARISON
# ═══════════════════════════════════════════════════════

class Simple1DCNN(nn.Module):
    def __init__(self, n_activity=4):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(1, 64, 7, padding=3), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 5, padding=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(128, 256, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(1)
        )
        self.sbp_head      = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 1))
        self.dbp_head      = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 1))
        self.stress_head   = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 1))
        self.activity_head = nn.Sequential(nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, n_activity))
    def forward(self, x):
        h = self.cnn(x).squeeze(-1)
        return {'sbp': self.sbp_head(h).squeeze(-1),
                'dbp': self.dbp_head(h).squeeze(-1),
                'stress': self.stress_head(h).squeeze(-1),
                'activity': self.activity_head(h)}


class SimpleLSTM(nn.Module):
    def __init__(self, n_activity=4):
        super().__init__()
        self.lstm = nn.LSTM(1, 128, num_layers=2, batch_first=True, dropout=0.1)
        self.sbp_head      = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        self.dbp_head      = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        self.stress_head   = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        self.activity_head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, n_activity))
    def forward(self, x):
        x_t = x.squeeze(1).unsqueeze(-1)   # (B, 512, 1)
        out, _ = self.lstm(x_t)
        h = out[:, -1, :]
        return {'sbp': self.sbp_head(h).squeeze(-1),
                'dbp': self.dbp_head(h).squeeze(-1),
                'stress': self.stress_head(h).squeeze(-1),
                'activity': self.activity_head(h)}


class SimpleTransformer(nn.Module):
    def __init__(self, n_activity=4):
        super().__init__()
        self.proj = nn.Linear(1, 64)
        enc_layer = nn.TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=256,
                                               dropout=0.1, batch_first=True)
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.sbp_head      = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        self.dbp_head      = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        self.stress_head   = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        self.activity_head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, n_activity))
    def forward(self, x):
        x_t = x.squeeze(1).unsqueeze(-1)   # (B, 512, 1)
        h = self.transformer(self.proj(x_t))
        h = self.pool(h.permute(0, 2, 1)).squeeze(-1)
        return {'sbp': self.sbp_head(h).squeeze(-1),
                'dbp': self.dbp_head(h).squeeze(-1),
                'stress': self.stress_head(h).squeeze(-1),
                'activity': self.activity_head(h)}


def train_and_eval_baseline(model_cls, signals, sbp, dbp, stress, activity,
                             epochs=8, batch_size=64):
    dataset = MultiTaskDataset(signals, sbp, dbp, stress, activity)
    n_val   = int(0.2 * len(dataset))
    train_ds, val_ds = random_split(dataset, [len(dataset)-n_val, n_val],
                                    generator=torch.Generator().manual_seed(42))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=0)

    model = model_cls().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=5e-4, weight_decay=1e-4)
    mse = nn.MSELoss()
    bce = nn.BCEWithLogitsLoss()
    ce  = nn.CrossEntropyLoss()

    for epoch in range(epochs):
        model.train()
        for x, targets in train_loader:
            x = x.to(DEVICE)
            out = model(x)
            loss = (mse(out['sbp'],      targets['sbp'].to(DEVICE))      * 0.5 +
                    mse(out['dbp'],      targets['dbp'].to(DEVICE))      * 0.5 +
                    bce(out['stress'],   targets['stress'].to(DEVICE))   * 1.0 +
                    ce( out['activity'], targets['activity'].to(DEVICE)) * 1.0)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    model.eval()
    p_sbp, t_sbp, p_dbp, t_dbp = [], [], [], []
    p_str, t_str, p_act, t_act  = [], [], [], []
    with torch.no_grad():
        for x, targets in val_loader:
            x = x.to(DEVICE)
            out = model(x)
            p_sbp.extend(out['sbp'].cpu().numpy())
            t_sbp.extend(targets['sbp'].numpy())
            p_dbp.extend(out['dbp'].cpu().numpy())
            t_dbp.extend(targets['dbp'].numpy())
            p_str.extend((torch.sigmoid(out['stress']) > 0.5).long().cpu().numpy())
            t_str.extend(targets['stress'].long().numpy())
            p_act.extend(out['activity'].argmax(1).cpu().numpy())
            t_act.extend(targets['activity'].numpy())

    return {
        'SBP_MAE':      round(mean_absolute_error(t_sbp, p_sbp), 2),
        'DBP_MAE':      round(mean_absolute_error(t_dbp, p_dbp), 2),
        'Stress_F1':    round(f1_score(t_str, p_str, average='binary', zero_division=0), 3),
        'Activity_Acc': round(accuracy_score(t_act, p_act), 3)
    }


def train_baseline_models(signals, sbp, dbp, stress, activity):
    log.info("="*60)
    log.info("PHASE 10 --- Baseline Model Comparison")
    log.info("="*60)
    baselines = {}
    for name, cls in [("1D CNN", Simple1DCNN),
                      ("LSTM",   SimpleLSTM),
                      ("Transformer", SimpleTransformer)]:
        log.info(f"  Training baseline: {name} ...")
        try:
            res = train_and_eval_baseline(cls, signals, sbp, dbp, stress, activity, epochs=8)
            baselines[name] = res
            log.info(f"  {name}: SBP_MAE={res['SBP_MAE']} | Stress_F1={res['Stress_F1']} | Act_Acc={res['Activity_Acc']}")
        except Exception as e:
            log.warning(f"  Baseline {name} failed: {e}")
            baselines[name] = {}
    return baselines


if __name__ == "__main__":
    main()

