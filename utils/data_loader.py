import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from configs.honghu import DATA_DIR, PCA_COMPONENTS, WINDOW_SIZE, TEST_RATIO, NUM_CLASSES, BATCH_SIZE_TRAIN

class TrainDS(Dataset):
    def __init__(self, X_train, y_train):
        self.len = X_train.shape[0]
        self.x_data = torch.FloatTensor(X_train)
        self.y_data = torch.LongTensor(y_train)

    def __getitem__(self, index):
        return self.x_data[index].squeeze(0), self.y_data[index]

    def __len__(self):
        return self.len


class TestDS(Dataset):
    def __init__(self, X_test, y_test):
        self.len = X_test.shape[0]
        self.x_data = torch.FloatTensor(X_test)
        self.y_data = torch.LongTensor(y_test)

    def __getitem__(self, index):
        return self.x_data[index].squeeze(0), self.y_data[index]

    def __len__(self):
        return self.len


def load_data():
    """Loads hyperspectral data and labels for the WHU-Hi-HongHu dataset."""
    data_file_path = DATA_DIR / 'WHU_Hi_HongHu.mat'
    labels_file_path = DATA_DIR / 'WHU_Hi_HongHu_gt.mat'

    data = sio.loadmat(data_file_path)['WHU_Hi_HongHu']
    labels = sio.loadmat(labels_file_path)['WHU_Hi_HongHu_gt']
    return data, labels


def apply_pca(X, num_components):
    new_X = np.reshape(X, (-1, X.shape[2]))
    pca = PCA(n_components=num_components, whiten=True)
    new_X = pca.fit_transform(new_X)
    new_X = np.reshape(new_X, (X.shape[0], X.shape[1], num_components))
    return new_X


def pad_with_zeros(X, margin=2):
    new_X = np.zeros((X.shape[0] + 2 * margin, X.shape[1] + 2 * margin, X.shape[2]))
    x_offset = margin
    y_offset = margin
    new_X[x_offset:X.shape[0] + x_offset, y_offset:X.shape[1] + y_offset, :] = X
    return new_X


def create_image_cubes(X, y, window_size, remove_zero_labels=True):
    margin = int(window_size / 2)
    zero_padded_X = pad_with_zeros(X, margin=margin)
    patches_data = np.zeros((X.shape[0] * X.shape[1], window_size, window_size, X.shape[2]))
    patches_labels = np.zeros((X.shape[0] * X.shape[1]))
    patch_index = 0
    for r in range(margin, zero_padded_X.shape[0] - margin):
        for c in range(margin, zero_padded_X.shape[1] - margin):
            patch = zero_padded_X[r - margin : r + margin + 1, c - margin : c + margin + 1]
            patches_data[patch_index, :, :, :] = patch
            patches_labels[patch_index] = y[r - margin, c - margin]
            patch_index += 1
    if remove_zero_labels:
        patches_data = patches_data[patches_labels > 0, :, :, :]
        patches_labels = patches_labels[patches_labels > 0]
        patches_labels -= 1
    return patches_data, patches_labels


def split_train_test_set(X, y, test_ratio, random_state=345):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_ratio, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test


def create_data_loaders():
    X, y_original = load_data()
    print('Hyperspectral data shape: ', X.shape)
    print('Original label map shape: ', y_original.shape)
    X_pca = apply_pca(X, num_components=PCA_COMPONENTS)
    print('Data shape after PCA: ', X_pca.shape)
    X_cubes, y_all_patches = create_image_cubes(X_pca, y_original, window_size=WINDOW_SIZE)
    print('Data cube X shape: ', X_cubes.shape)
    print('Data cube y_all_patches shape: ', y_all_patches.shape)
    unique_all_patches, counts_all_patches = np.unique(y_all_patches, return_counts=True)
    class_distribution_all_patches = dict(zip(unique_all_patches, counts_all_patches))
    print(f"Full dataset class distribution (labels 0-{NUM_CLASSES-1}): {class_distribution_all_patches}")
    X_train, X_test, y_train, y_test = split_train_test_set(X_cubes, y_all_patches, TEST_RATIO)
    print('X_train shape: ', X_train.shape)
    print('X_test shape: ', X_test.shape)
    unique_train, counts_train = np.unique(y_train, return_counts=True)
    class_distribution_train = dict(zip(unique_train, counts_train))
    print(f"Training set class distribution (labels 0-{NUM_CLASSES-1}): {class_distribution_train}")

    unique_test, counts_test = np.unique(y_test, return_counts=True)
    class_distribution_test = dict(zip(unique_test, counts_test))
    print(f"Test set class distribution (labels 0-{NUM_CLASSES-1}): {class_distribution_test}")


    X_cubes_tensor = X_cubes.reshape(-1, WINDOW_SIZE, WINDOW_SIZE, PCA_COMPONENTS, 1).transpose(0, 4, 3, 1, 2)
    X_train_tensor = X_train.reshape(-1, WINDOW_SIZE, WINDOW_SIZE, PCA_COMPONENTS, 1).transpose(0, 4, 3, 1, 2)
    X_test_tensor = X_test.reshape(-1, WINDOW_SIZE, WINDOW_SIZE, PCA_COMPONENTS, 1).transpose(0, 4, 3, 1, 2)
    print('After transpose: X_train_tensor shape: ', X_train_tensor.shape)
    print('After transpose: X_test_tensor shape: ', X_test_tensor.shape)
    all_data_dataset = TestDS(X_cubes_tensor, y_all_patches)
    train_dataset = TrainDS(X_train_tensor, y_train)
    test_dataset = TestDS(X_test_tensor, y_test)
    train_loader = DataLoader(dataset=train_dataset, batch_size=BATCH_SIZE_TRAIN, shuffle=True, num_workers=0, pin_memory=True)
    test_loader = DataLoader(dataset=test_dataset, batch_size=BATCH_SIZE_TRAIN, shuffle=False, num_workers=0, pin_memory=True)
    all_data_loader = DataLoader(dataset=all_data_dataset, batch_size=BATCH_SIZE_TRAIN, shuffle=False, num_workers=0, pin_memory=True)
    return train_loader, test_loader, all_data_loader, y_original, class_distribution_train, class_distribution_test
