
import sys
import os

# Add src to sys.path
sys.path.append(os.path.join(os.getcwd(), 'src'))

from preprocessing import preprocess_all_datasets

if __name__ == "__main__":
    preprocess_all_datasets()
