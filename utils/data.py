import os
import numpy as np
import scipy.io as sio
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split

def LoadHSIData(method, data_path):
  """
  Loads Hyperspectral Image (HSI) and corresponding Ground Truth (GT) data.

  Args:
      method (str): The name of the dataset to load ('PaviaU_gt' or 'Salinas').

  Returns:
      tuple: A tuple containing the HSI dataset, GT, number of classes,
             and a list of class names.
  """
  if method == 'PaviaU_gt':
      Dataset = sio.loadmat(os.path.join(data_path, 'PaviaU.mat'))['paviaU']
      GT = sio.loadmat(os.path.join(data_path, 'PaviaU_gt.mat'))['paviaU_gt']
      Num_Classes = 9
      target_names = ['Asphalt','Meadows','Gravel','Trees', 'Painted','Soil','Bitumen',
                      'Bricks','Shadows']
  elif method == 'Salinas':
      Dataset = sio.loadmat(os.path.join(data_path, 'Salinas_corrected.mat'))['salinas_corrected']
      GT = sio.loadmat(os.path.join(data_path, 'Salinas_gt.mat'))['salinas_gt']
      Num_Classes = 16
      target_names = ['Weeds_1','Weeds_2','Fallow',
                      'Fallow_rough_plow','Fallow_smooth', 'Stubble','Celery',
                      'Grapes_untrained','Soil_vinyard_develop','Corn_Weeds',
                      'Lettuce_4wk','Lettuce_5wk','Lettuce_6wk',
                      'Lettuce_7wk', 'Vinyard_untrained','Vinyard_trellis']

  else:
      raise ValueError(f"Unsupported dataset: {method}")
  return Dataset, GT, Num_Classes, target_names

def DLMethod(HSI, NC=75):
  """
  Performs Dimensionality Reduction on HSI using PCA.

  Args:
      HSI (np.ndarray): The hyperspectral image.
      NC (int): The number of components to keep.

  Returns:
      np.ndarray: The dimensionality-reduced HSI.
  """
  RHSI = np.reshape(HSI, (-1, HSI.shape[2]))
  pca = PCA(n_components=NC, whiten=True)
  RHSI = pca.fit_transform(RHSI)
  RHSI = np.reshape(RHSI, (HSI.shape[0], HSI.shape[1], NC))
  return RHSI

def split_indices(gt, test_ratio=0.9, validation_ratio=0.5, seed=42):
    flat = gt.ravel()
    train, val, test, counts = [], [], [], []
    for label in np.unique(flat):
        if label == 0:
            continue
        tr, te = train_test_split(np.flatnonzero(flat == label), test_size=test_ratio, random_state=seed)
        tr, va = train_test_split(tr, test_size=validation_ratio, random_state=seed)
        train.extend(tr); val.extend(va); test.extend(te)
        counts.append((label, len(tr), len(va), len(te)))
    return tuple(np.asarray(x, dtype=np.int64) for x in (train, val, test)) + (pd.DataFrame(counts, columns=['Class','Training','Validation','Test']),)


def extract_patches(hsi, indices, window_size):
    # Same zero padding and even-window offset as the supplied implementation.
    margin = window_size // 2
    padded = np.pad(hsi, ((margin, margin), (margin, margin), (0, 0)))
    rows, cols = np.unravel_index(indices, hsi.shape[:2])
    patches = np.empty((len(indices), window_size, window_size, hsi.shape[-1], 1), dtype=np.float32)
    for i, (r, c) in enumerate(zip(rows, cols)):
        patches[i, ..., 0] = padded[r:r+window_size, c:c+window_size]
    return patches
