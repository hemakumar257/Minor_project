import numpy as np
from scipy import signal
from scipy.signal import find_peaks

def compute_sample_entropy(time_series, sample_length=2, tolerance=0.2):
    """
    Computes sample entropy (SampEn).
    """
    n = len(time_series)
    r = tolerance * np.std(time_series)
    
    def _phi(m):
        x = np.array([time_series[i:i+m] for i in range(n - m + 1)])
        C = np.sum(np.max(np.abs(x[:, None, :] - x[None, :, :]), axis=2) <= r, axis=0) - 1
        return np.sum(C) / (n - m + 1) / (n - m)
        
    phi_m = _phi(sample_length)
    phi_m1 = _phi(sample_length + 1)
    
    if phi_m == 0 or phi_m1 == 0:
        return 0.0
    return -np.log(phi_m1 / phi_m)

def extract_morphological_features(sig, fs=64):
    """
    Extracts Reflection Index (RI) and Stiffness Index (SI) proxy.
    Upsamples the signal slightly for better peak resolution.
    """
    # Upsample by factor of 4 for better peak detection resolution
    factor = 4
    fs_upsampled = fs * factor
    sig_upsampled = signal.resample(sig, len(sig) * factor)
    
    # 1. Find systolic peaks
    # Heart rate typical bounds (40-200 bpm)
    min_dist = int((60/200) * fs_upsampled) 
    sys_peaks, _ = find_peaks(sig_upsampled, distance=min_dist, prominence=0.1)
    
    if len(sys_peaks) < 2:
        return 0.0, 0.0 # Cannot compute
        
    ris = []
    sis = []
    
    for i in range(len(sys_peaks) - 1):
        # Look for diastolic peak between two systolic peaks
        start_idx = sys_peaks[i]
        end_idx = sys_peaks[i+1]
        segment = sig_upsampled[start_idx:end_idx]
        
        # Diastolic peak is typically after the dicrotic notch
        # We look for a secondary peak in this segment
        # In standardized PPG, sometimes only inflection points exist.
        dias_peaks, props = find_peaks(segment, prominence=0.01)
        
        if len(dias_peaks) > 0:
            dias_idx = dias_peaks[0]
            
            sys_amp = sig_upsampled[start_idx]
            dias_amp = segment[dias_idx]
            time_delay = dias_idx / fs_upsampled
            
            if sys_amp > 0 and time_delay > 0:
                ri = dias_amp / sys_amp
                si_proxy = 1.0 / time_delay # SI is usually height/time_delay. We use proxy.
                ris.append(ri)
                sis.append(si_proxy)
                
    if not ris:
        return 0.0, 0.0
        
    return np.mean(ris), np.mean(sis)

def compute_harmonic_ratio(sig, fs=64):
    """
    Computes ratio of 3rd harmonic to 1st harmonic (fundamental).
    """
    freqs = np.fft.rfftfreq(len(sig), d=1/fs)
    fft_mag = np.abs(np.fft.rfft(sig))
    
    # Ignore DC component
    freqs = freqs[1:]
    fft_mag = fft_mag[1:]
    
    # Fundamental frequency (heart rate) is usually max peak between 0.5 and 3.5 Hz
    valid_idx = (freqs >= 0.5) & (freqs <= 3.5)
    if not np.any(valid_idx):
        return 0.0
        
    f0_idx = np.argmax(fft_mag[valid_idx])
    f0 = freqs[valid_idx][f0_idx]
    mag_f0 = fft_mag[valid_idx][f0_idx]
    
    # 3rd harmonic is at 3 * f0
    f3_target = 3 * f0
    # Find closest frequency bin
    f3_idx = np.argmin(np.abs(freqs - f3_target))
    mag_f3 = fft_mag[f3_idx]
    
    if mag_f0 == 0:
        return 0.0
        
    return mag_f3 / mag_f0

def compute_mdi_for_window(sig, fs=64, weights=None):
    """
    Computes the Microvascular Dysfunction Index (MDI) for a single PPG window.
    MDI = w1 * RI + w2 * SI + w3 * Entropy + w4 * Harmonic Ratio
    """
    if weights is None:
        weights = {'ri': 0.25, 'si': 0.25, 'entropy': 0.25, 'harmonic': 0.25}
        
    # 1. Reflection & Stiffness Index
    ri, si = extract_morphological_features(sig, fs=fs)
    
    # 2. Sample Entropy (downsample heavily or use small window for speed)
    # Using every 4th sample to speed up computation for 512-sample window
    samp_en = compute_sample_entropy(sig[::4]) 
    
    # 3. Harmonic Ratio
    hr = compute_harmonic_ratio(sig, fs=fs)
    
    mdi = (weights['ri'] * ri) + (weights['si'] * si) + (weights['entropy'] * samp_en) + (weights['harmonic'] * hr)
    
    return mdi, {'ri': ri, 'si': si, 'entropy': samp_en, 'harmonic': hr}
