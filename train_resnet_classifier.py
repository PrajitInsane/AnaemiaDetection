#!/usr/bin/env python3
"""
Stage 2: ResNet50/EfficientNet Classifier for RBC Cell Classification
Trains on cropped cells from Zenodo dataset
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from torchvision.datasets import ImageFolder
from pathlib import Path
import argparse
from tqdm import tqdm
import json
from datetime import datetime
from PIL import Image

class RobustImageFolder(ImageFolder):
    """ImageFolder that skips corrupted images"""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Filter out corrupted images at initialization
        valid_samples = []
        for path, target in self.samples:
            try:
                Image.open(path).verify()
                valid_samples.append((path, target))
            except Exception as e:
                print(f"Skipping corrupted: {path}")
        self.samples = valid_samples
        self.imgs = self.samples

class RBCClassifier:
    def __init__(self, model_name="resnet50", device="cuda", num_classes=13):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.num_classes = num_classes
        self.model_name = model_name
        
        print(f"Loading {model_name} on {self.device}...")
        
        if model_name == "resnet50":
            self.model = models.resnet50(pretrained=True)
            self.model.fc = nn.Linear(2048, num_classes)
        elif model_name == "efficientnet_b3":
            self.model = models.efficientnet_b3(pretrained=True)
            self.model.classifier[-1] = nn.Linear(1536, num_classes)
        elif model_name == "efficientnet_b4":
            self.model = models.efficientnet_b4(pretrained=True)
            self.model.classifier[-1] = nn.Linear(1792, num_classes)
        else:
            raise ValueError(f"Unknown model: {model_name}")
        
        self.model = self.model.to(self.device)
        self.best_acc = 0
        self.best_model_path = None
    
    def get_transforms(self):
        """Data augmentation for training"""
        train_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomRotation(25),
            transforms.RandomAffine(degrees=0, translate=(0.15, 0.15), scale=(0.85, 1.15)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomVerticalFlip(0.5),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.5)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
        
        return train_transform, val_transform
    
    def train(self, train_dir, val_dir=None, epochs=100, batch_size=32, lr=0.001):
        """Train classifier"""
        
        train_transform, val_transform = self.get_transforms()
        
        # Load datasets
        print(f"\nLoading training data from {train_dir}...")
        train_dataset = RobustImageFolder(train_dir, transform=train_transform)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                                 shuffle=True, num_workers=0)
        
        val_loader = None
        if val_dir and os.path.exists(val_dir):
            print(f"Loading validation data from {val_dir}...")
            val_dataset = RobustImageFolder(val_dir, transform=val_transform)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, 
                                   shuffle=False, num_workers=0)
        
        # Setup training
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.SGD(self.model.parameters(), lr=lr, momentum=0.9, weight_decay=0.0005)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        
        # Training loop
        print(f"\nTraining {self.model_name} for {epochs} epochs...")
        print(f"Classes: {train_dataset.classes}")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        checkpoint_dir = Path("runs/classifier") / f"resnet_{timestamp}"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.best_model_path = checkpoint_dir / "best.pt"
        
        for epoch in range(epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            with tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [TRAIN]") as pbar:
                for images, labels in pbar:
                    images = images.to(self.device)
                    labels = labels.to(self.device)
                    
                    optimizer.zero_grad()
                    outputs = self.model(images)
                    loss = criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()
                    
                    train_loss += loss.item()
                    _, predicted = outputs.max(1)
                    train_total += labels.size(0)
                    train_correct += predicted.eq(labels).sum().item()
                    
                    acc = 100.0 * train_correct / train_total
                    pbar.set_postfix({'loss': f'{train_loss/train_total:.4f}', 'acc': f'{acc:.2f}%'})
            
            train_acc = 100.0 * train_correct / train_total
            train_loss = train_loss / train_total
            
            # Validation phase
            val_acc = 0.0
            if val_loader:
                self.model.eval()
                val_correct = 0
                val_total = 0
                
                with torch.no_grad():
                    with tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [VAL]") as pbar:
                        for images, labels in pbar:
                            images = images.to(self.device)
                            labels = labels.to(self.device)
                            
                            outputs = self.model(images)
                            _, predicted = outputs.max(1)
                            val_total += labels.size(0)
                            val_correct += predicted.eq(labels).sum().item()
                            
                            val_acc_iter = 100.0 * val_correct / val_total
                            pbar.set_postfix({'acc': f'{val_acc_iter:.2f}%'})
                
                val_acc = 100.0 * val_correct / val_total
            
            scheduler.step()
            
            # Save best model (either on val_acc or train_acc if val is empty/corrupted)
            metric = val_acc if val_acc > 0 else train_acc
            if metric > self.best_acc:
                self.best_acc = metric
                torch.save(self.model.state_dict(), self.best_model_path)
                print(f"\n✅ Best model saved: {self.best_model_path}")
            
            print(f"Epoch {epoch+1} - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%\n")
        
        # Save metadata
        metadata = {
            'model': self.model_name,
            'num_classes': self.num_classes,
            'classes': train_dataset.classes,
            'best_accuracy': self.best_acc,
            'timestamp': timestamp,
            'epochs_trained': epochs,
            'batch_size': batch_size,
            'learning_rate': lr,
        }
        
        with open(checkpoint_dir / "metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"\n{'='*70}")
        print(f"✅ Training complete!")
        print(f"Best accuracy: {self.best_acc:.2f}%")
        print(f"Model saved to: {checkpoint_dir}")
        print(f"{'='*70}\n")
        
        return self.best_model_path

def main():
    parser = argparse.ArgumentParser(description="Train RBC Classifier")
    parser.add_argument('--train-dir', default='data_two_stage/resnet_classification/train',
                       help='Training data directory')
    parser.add_argument('--val-dir', default='data_two_stage/resnet_classification/val',
                       help='Validation data directory')
    parser.add_argument('--model', default='efficientnet_b3', 
                       choices=['resnet50', 'efficientnet_b3', 'efficientnet_b4'],
                       help='Model architecture')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate')
    parser.add_argument('--device', default='cuda', help='Device (cuda or cpu)')
    
    args = parser.parse_args()
    
    # Auto-detect number of classes from training data
    train_data = RobustImageFolder(args.train_dir)
    num_classes = len(train_data.classes)
    print(f"Auto-detected {num_classes} classes: {train_data.classes}")
    
    classifier = RBCClassifier(model_name=args.model, device=args.device, num_classes=num_classes)
    classifier.train(args.train_dir, args.val_dir, args.epochs, args.batch_size, args.lr)

if __name__ == "__main__":
    main()
