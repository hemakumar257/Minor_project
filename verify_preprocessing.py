import h5py
import numpy as np
import os

processed_dir = 'data/processed'

datasets = ['ppg_dalia', 'wesad', 'vitaldb', 'bp_assessment', 'bidmc']

for ds in datasets:
    h5_path = os.path.join(processed_dir, f'{ds}_processed.h5')
    if os.path.exists(h5_path):
        with h5py.File(h5_path, 'r') as f:
            print(f"\n{ds}:")
            for split in ['train', 'val', 'test']:
                if split in f:
                    signals = f[split]['signals']
                    labels = f[split]['labels']
                    print(f"  {split}: signals shape {signals.shape}, labels shape {labels.shape}")
                    print(f"    Signals dtype: {signals.dtype}", end="")
                    if signals.shape[0] > 0:
                        print(f", range: [{signals[:].min():.3f}, {signals[:].max():.3f}]")
                    else:
                        print(", empty array")
                    print(f"    Labels dtype: {labels.dtype}", end="")
                    if labels.shape[0] > 0:
                        print(f", range: [{labels[:].min():.3f}, {labels[:].max():.3f}]")
                    else:
                        print(", empty array")
                else:
                    print(f"  {split}: missing")
    else:
        print(f"{ds}: file not found at {h5_path}")

print("\nVerification complete.")