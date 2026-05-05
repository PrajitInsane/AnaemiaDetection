from torch.utils.data import Dataset, WeightedRandomSampler
import os
import cv2
import torch
import numpy as np
from torchvision import transforms
from PIL import Image

# -------- CLASS MAP --------
CLASS_MAP = {
    "Normal cell": 0,
    "Macrocyte": 1,
    "Microcyte": 2,
    "Spherocyte": 3,
    "Target cell": 4,
    "Stomatocyte": 5,
    "Ovalocyte": 6,
    "Teardrop": 7,
    "Burr cell": 8,
    "Schistocyte": 9,
    "Hypochromia": 10,
    "Elliptocyte": 11
}

# Classes to apply extra augmentations
MINORITY_CLASSES = [CLASS_MAP["Macrocyte"], CLASS_MAP["Elliptocyte"], CLASS_MAP["Microcyte"]]

class RBCDataset(Dataset):
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

        # Extra augmentations for minority classes
        self.minority_aug = transforms.Compose([
            transforms.RandomRotation(30),
            transforms.GaussianBlur(kernel_size=(5,5), sigma=(0.1,2.0)),
            transforms.ToTensor(),
            transforms.Resize((224,224)),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
        ])

        # Default transform for majority classes
        self.default_aug = transforms.Compose([
            transforms.Resize((224,224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = cv2.imread(self.image_paths[idx])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(img)  # convert to PIL for transforms

        label = self.labels[idx]

        # Apply minority augmentation if needed
        if label in MINORITY_CLASSES:
            img = self.minority_aug(img)
        elif self.transform:
            img = self.transform(img)
        else:
            img = self.default_aug(img)

        # Morphology placeholder
        morph = np.zeros(6, dtype=np.float32)

        return img, torch.tensor(morph, dtype=torch.float32), torch.tensor(label, dtype=torch.long)


# Weighted random sampler
def get_sampler(labels):
    class_counts = np.bincount(labels, minlength=len(CLASS_MAP))
    class_counts[class_counts == 0] = 1
    class_weights = 1.0 / class_counts
    sample_weights = [class_weights[l] for l in labels]
    return WeightedRandomSampler(sample_weights, len(sample_weights))