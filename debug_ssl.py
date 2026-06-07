import sys
sys.path.append('src')

from ssl_train import train_ssl

# Small debug config
config = {
    'batch_size': 16,
    'lr': 1e-3,
    'epochs': 5
}

print("Starting SSL debug run with 1000 samples, 5 epochs...")
train_ssl(config, max_samples=1000)
print("SSL debug complete.")