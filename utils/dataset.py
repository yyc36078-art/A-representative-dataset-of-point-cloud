"""
Point Cloud Dataset for segmentation.
Loads .txt files with format: X Y Z R G B Label
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset


class PointCloudSegDataset(Dataset):
    """
    Dataset for point cloud segmentation.
    Each sample is a point cloud loaded from a .txt file with columns: X Y Z R G B Label
    """

    def __init__(self, file_list, num_points=4096, augment=False, normalize=True):
        """
        Args:
            file_list: list of paths to .txt point cloud files
            num_points: number of points to sample per cloud
            augment: whether to apply data augmentation
            normalize: whether to normalize XYZ coordinates
        """
        self.file_list = file_list
        self.num_points = num_points
        self.augment = augment
        self.normalize = normalize

        # Pre-load all data into memory for speed
        self.data = []
        for f in file_list:
            pts = np.loadtxt(f, dtype=np.float32)
            self.data.append(pts)

        # Compute global stats for normalization
        all_xyz = np.vstack([d[:, :3] for d in self.data])
        self.xyz_mean = all_xyz.mean(axis=0)
        self.xyz_std = all_xyz.std(axis=0) + 1e-8

        # Print dataset info
        total_pts = sum(len(d) for d in self.data)
        all_labels = np.concatenate([d[:, -1] for d in self.data])
        unique, counts = np.unique(all_labels.astype(int), return_counts=True)
        print(f"  Loaded {len(file_list)} files, {total_pts} total points")
        for u, c in zip(unique, counts):
            print(f"    Class {u}: {c} points ({100*c/len(all_labels):.1f}%)")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        pts = self.data[idx]
        xyz = pts[:, :3].copy()
        rgb = pts[:, 3:6].copy()
        labels = pts[:, 6].astype(np.int64)

        # Normalize XYZ
        if self.normalize:
            xyz = (xyz - self.xyz_mean) / self.xyz_std

        # Sample or pad to fixed number of points
        n = len(xyz)
        if n >= self.num_points:
            choice = np.random.choice(n, self.num_points, replace=False)
        else:
            choice = np.random.choice(n, self.num_points, replace=True)

        xyz = xyz[choice]
        rgb = rgb[choice]
        labels = labels[choice]

        # Data augmentation
        if self.augment:
            xyz = self._augment(xyz)

        # Combine features: [N, 6] = XYZ + RGB
        features = np.concatenate([xyz, rgb], axis=1)

        return (
            torch.from_numpy(features).float(),   # [N, 6]
            torch.from_numpy(labels).long(),       # [N]
        )

    def _augment(self, xyz):
        """Apply random augmentations to XYZ coordinates."""
        # Random rotation around Z-axis
        theta = np.random.uniform(0, 2 * np.pi)
        c, s = np.cos(theta), np.sin(theta)
        R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
        xyz = xyz @ R.T

        # Random jitter
        xyz += np.random.normal(0, 0.01, size=xyz.shape).astype(np.float32)

        # Random scaling
        scale = np.random.uniform(0.9, 1.1)
        xyz *= scale

        return xyz


def get_class_weights(dataset):
    """Compute inverse frequency class weights for imbalanced data."""
    all_labels = []
    for pts in dataset.data:
        all_labels.append(pts[:, -1].astype(int))
    all_labels = np.concatenate(all_labels)
    unique, counts = np.unique(all_labels, return_counts=True)
    weights = 1.0 / (counts.astype(np.float32) + 1e-8)
    weights = weights / weights.sum() * len(unique)
    return torch.from_numpy(weights).float()


def prepare_dataloaders(data_dir, num_points=4096, batch_size=4, val_split=0.2, test_split=0.1):
    """
    Prepare train/val/test dataloaders from a directory of .txt files.
    """
    from torch.utils.data import DataLoader

    # Collect all .txt files (exclude __MACOSX)
    txt_files = []
    for root, dirs, files in os.walk(data_dir):
        if '__MACOSX' in root:
            continue
        for f in sorted(files):
            if f.endswith('.txt'):
                txt_files.append(os.path.join(root, f))

    print(f"Found {len(txt_files)} point cloud files")
    for f in txt_files:
        print(f"  {os.path.basename(f)}: {sum(1 for _ in open(f))} points")

    # Split files into train/val/test
    np.random.seed(42)
    n = len(txt_files)
    indices = np.random.permutation(n)
    n_test = max(1, int(n * test_split))
    n_val = max(1, int(n * val_split))
    n_train = n - n_val - n_test

    train_files = [txt_files[i] for i in indices[:n_train]]
    val_files = [txt_files[i] for i in indices[n_train:n_train + n_val]]
    test_files = [txt_files[i] for i in indices[n_train + n_val:]]

    print(f"\nSplit: {n_train} train, {n_val} val, {n_test} test files")

    print("\n--- Train set ---")
    train_dataset = PointCloudSegDataset(train_files, num_points, augment=True)
    print("\n--- Val set ---")
    val_dataset = PointCloudSegDataset(val_files, num_points, augment=False)
    val_dataset.xyz_mean = train_dataset.xyz_mean
    val_dataset.xyz_std = train_dataset.xyz_std
    print("\n--- Test set ---")
    test_dataset = PointCloudSegDataset(test_files, num_points, augment=False)
    test_dataset.xyz_mean = train_dataset.xyz_mean
    test_dataset.xyz_std = train_dataset.xyz_std

    # Class weights from training set
    class_weights = get_class_weights(train_dataset)
    print(f"\nClass weights: {class_weights.numpy()}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader, test_loader, class_weights
