from pathlib import Path
import os
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("RIHP_DATA_DIR", ROOT / "data"))
DATASET_NAME = 'WHU_Hi_HongHu'
BATCH_SIZE_TRAIN = 128
PCA_COMPONENTS = 64
WINDOW_SIZE = 9
TEST_RATIO = 0.99
NUM_CLASSES = 22
EPOCHS = 100
DEVICE_ID = int(os.environ.get("RIHP_GPU", "0"))
MODEL_DIR = ROOT / 'outputs' / 'checkpoints'
RESULTS_DIR = ROOT / 'outputs' / 'results'

def get_device():
    if not torch.cuda.is_available():
        return torch.device('cpu')
    if not 0 <= DEVICE_ID < torch.cuda.device_count():
        raise ValueError('RIHP_GPU must identify an available CUDA device.')
    return torch.device(f'cuda:{DEVICE_ID}')
