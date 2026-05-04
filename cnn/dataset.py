# cnn/dataset.py
from torch.utils.data import Dataset, WeightedRandomSampler
import os
import cv2
import torch
import numpy as np

class RBCDataset(Dataset):
    def __init__(self, image_paths, labels, transform):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = cv2.imread(self.image_paths[idx])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.transform:
            img = self.transform(img)

        label = self.labels[idx]
        morph = np.zeros(6, dtype=np.float32)  # placeholder for training

        return img, torch.tensor(morph, dtype=torch.float32), torch.tensor(label, dtype=torch.long)


def get_sampler(labels):
    class_counts = np.bincount(labels, minlength=12)
    class_weights = np.maximum(1. / class_counts, 10.0)  # cap to avoid inf
    sample_weights = [class_weights[l] for l in labels]
    return WeightedRandomSampler(sample_weights, len(sample_weights))
