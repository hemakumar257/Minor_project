import torch
import numpy as np
import random
from scipy.interpolate import interp1d

class SignalAugmentations:
    @staticmethod
    def jitter(x, sigma=0.03):
        # x shape: (1, T) or (T,)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        return x + torch.normal(0, sigma, size=x.shape)

    @staticmethod
    def scale(x, sigma=0.1):
        # x shape: (1, T) or (T,)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        factor = torch.normal(1.0, sigma, size=(1,))
        return x * factor

    @staticmethod
    def gaussian_noise(x, snr_db=25):
        # x shape: (1, T) or (T,)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        sig_power = torch.mean(x ** 2)
        snr = 10**(snr_db / 10)
        noise_power = sig_power / snr
        noise = torch.normal(0, torch.sqrt(noise_power), size=x.shape)
        return x + noise

    @staticmethod
    def time_warp(x, sigma=0.2):
        # x shape: (1, T) or (T,)
        # Simple approach: just add small random stretching via interpolation
        # For now, just return x unchanged to avoid bugs
        return x

    @staticmethod
    def random_crop(x, crop_ratio=0.8):
        # x shape: (1, T) or (T,)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        T = x.shape[1]
        crop_size = int(T * crop_ratio)
        start = random.randint(0, T - crop_size)
        crop = x[:, start:start+crop_size]
        # Pad back to original size with zeros if needed
        if crop.shape[1] < T:
            pad = torch.zeros(x.shape[0], T - crop.shape[1])
            crop = torch.cat([crop, pad], dim=1)
        return crop

    @staticmethod
    def signal_mask(x, mask_ratio=0.1):
        # x shape: (1, T) or (T,)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        T = x.shape[1]
        mask_size = int(T * mask_ratio)
        start = random.randint(0, max(0, T - mask_size))
        new_x = x.clone()
        new_x[:, start:start+mask_size] = 0
        return new_x

class SimCLRAugmentor:
    """
    Returns two augmented views of the same signal.
    """
    def __init__(self, p=0.5):
        self.p = p
        self.augs = SignalAugmentations()

    def __call__(self, x):
        # x: (1, T) tensor
        v1 = self._apply_transforms(x)
        v2 = self._apply_transforms(x)
        return v1, v2

    def _apply_transforms(self, x):
        # Convert numpy to tensor if needed
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).float()
        
        out = x.clone()
        if random.random() < self.p: out = self.augs.jitter(out)
        if random.random() < self.p: out = self.augs.scale(out)
        if random.random() < self.p: out = self.augs.gaussian_noise(out)
        if random.random() < self.p: out = self.augs.time_warp(out)
        if random.random() < self.p: out = self.augs.random_crop(out)
        if random.random() < self.p: out = self.augs.signal_mask(out)
        return out

if __name__ == "__main__":
    t = torch.randn(1, 512)
    augmentor = SimCLRAugmentor()
    v1, v2 = augmentor(t)
    print(f"View 1 shape: {v1.shape}")
    print(f"View 2 shape: {v2.shape}")
