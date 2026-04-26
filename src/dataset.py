import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class KittiPointCloudDataset(Dataset):
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.classes = ['Car', 'Pedestrian', 'Cyclist']
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        self.filepaths = []
        self.labels = []

        for cls_name in self.classes:
            cls_dir = os.path.join(data_dir, cls_name)
            files = glob.glob(os.path.join(cls_dir, '*.npy'))
            self.filepaths.extend(files)
            self.labels.extend([self.class_to_idx[cls_name]] * len(files))

    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, idx):
        points = np.load(self.filepaths[idx])

        points = points - np.mean(points, axis=0)
        max_dist = np.max(np.sqrt(np.sum(points ** 2, axis=1)))
        if max_dist > 0:
            points = points / max_dist

        points_tensor = torch.tensor(points, dtype=torch.float32)
        points_tensor = points_tensor.transpose(0, 1)
        label_tensor = torch.tensor(self.labels[idx], dtype=torch.long)

        return points_tensor, label_tensor


def get_dataloaders(data_dir, batch_size=32, train_split=0.8):
    dataset = KittiPointCloudDataset(data_dir)
    train_size = int(train_split * len(dataset))
    val_size = len(dataset) - train_size

    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader