# cnn/model.py
import torch
import torch.nn as nn
from torchvision import models

class RBCClassifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.backbone = models.efficientnet_b4(pretrained=True)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()

        self.fc = nn.Sequential(
            nn.Linear(in_features + 6, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    def forward(self, x, morph):
        features = self.backbone(x)
        combined = torch.cat([features, morph], dim=1)
        return self.fc(combined)