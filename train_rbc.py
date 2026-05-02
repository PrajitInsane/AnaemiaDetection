#!/usr/bin/env python3
"""
RBC Cell Segmentation - Optimized Training Script
=================================================
Uses YOLOv8x-seg with optimized hyperparameters for:
- Better mask precision (higher resolution, reduced augmentation)
- Higher confidence scores (lower learning rate, longer training)
- Better detection rate (class rebalancing, proper NMS)

Key Changes:
- Image size: 640 -> 896 for better precision
- Epochs: 300 for optimized convergence time
- Augmentation: Reduced mosaic/mixup for cleaner masks
- Learning rate: 0.0001 for stable fine-tuning
- Loss: Balanced cls weight for better classification
- Inference: Multi-scale detection for maximum cell coverage

Usage:
    python train_rbc.py

With Docker:
    docker-compose run train
"""

import os
import yaml
import time
import torch
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from datetime import datetime


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def get_model(config: dict) -> YOLO:
    """Initialize YOLOv8x-seg model with optimized settings."""
    model_name = config['model']['name']
    print(f"Loading model: {model_name}")
    
    model = YOLO(model_name)
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    return model


def train_model(model: YOLO, config: dict) -> None:
    """Train the model with optimized hyperparameters."""
    
    # Paths
    dataset_path = config['dataset']['path']
    yaml_path = os.path.join(dataset_path, config['dataset']['yaml'])
    
    # Training parameters from config
    train_config = config['training']
    
    print("\n" + "="*60)
    print("Starting RBC Cell Segmentation Training (Optimized)")
    print("="*60)
    print(f"Model: {config['model']['name']}")
    print(f"Image Size: {config['model']['imgsz']}")
    print(f"Epochs: {train_config['epochs']}")
    print(f"Batch Size: {train_config['batch']}")
    print(f"Optimizer: {train_config['optimizer']}")
    print(f"Initial LR: {train_config['lr0']}")
    print(f"Dataset: {yaml_path}")
    print("="*60 + "\n")
    
    # Training results directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    project = config['output']['project']
    name = f"{config['output']['name']}_{timestamp}"
    
    results = model.train(
        # Dataset
        data=yaml_path,
        save=True,
        
        # Model settings
        imgsz=config['model']['imgsz'],
        pretrained=config['model']['pretrained'],
        resume=config['model']['resume'],
        
        # Training hyperparameters
        epochs=train_config['epochs'],
        batch=train_config['batch'],
        patience=train_config['patience'],
        optimizer=train_config['optimizer'],
        lr0=train_config['lr0'],
        lrf=train_config['lrf'],
        momentum=train_config['momentum'],
        weight_decay=train_config['weight_decay'],
        warmup_epochs=train_config['warmup_epochs'],
        warmup_momentum=train_config['warmup_momentum'],
        
        # Loss gains
        box=train_config['box'],
        cls=train_config['cls'],
        dfl=train_config['dfl'],
        
        # Output settings
        project=project,
        name=name,
        save_period=config['output']['save_period'],
        plots=config['output']['plots'],
        save_txt=config['output']['save_txt'],
        save_json=config['output']['save_json'],
        
        # Advanced settings
        close_mosaic=train_config['close_mosaic'],
        amp=train_config['amp'],
        
        # Augmentation (from config - now reduced)
        hsv_h=config['augmentation']['hsv_h'],
        hsv_s=config['augmentation']['hsv_s'],
        hsv_v=config['augmentation']['hsv_v'],
        degrees=config['augmentation']['degrees'],
        translate=config['augmentation']['translate'],
        scale=config['augmentation']['scale'],
        shear=config['augmentation']['shear'],
        flipud=config['augmentation']['flipud'],
        fliplr=config['augmentation']['fliplr'],
        mosaic=config['augmentation']['mosaic'],
        mixup=config['augmentation']['mixup'],
        copy_paste=config['augmentation']['copy_paste'],
        
        # Device
        device=config['model']['device'],
        
        # DataLoader workers
        workers=train_config.get('workers', 0),
        
        # Verbose
        verbose=True,
    )
    
    # Print final results
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    print(f"Best mAP50-95: {results.box.map:.4f}")
    print(f"Best mAP50: {results.box.map50:.4f}")
    print(f"Results saved to: {os.path.join(project, name)}")
    
    # Save training summary
    summary = {
        'timestamp': timestamp,
        'model': config['model']['name'],
        'epochs': train_config['epochs'],
        'batch': train_config['batch'],
        'imgsz': config['model']['imgsz'],
        'best_map50_95': float(results.box.map),
        'best_map50': float(results.box.map50),
        'results_dir': os.path.join(project, name),
    }
    
    summary_path = os.path.join(project, name, 'training_summary.yaml')
    with open(summary_path, 'w') as f:
        yaml.dump(summary, f)
    
    print(f"Training summary saved to: {summary_path}")


def validate_model(model: YOLO, config: dict) -> None:
    """Validate the trained model."""
    dataset_path = config['dataset']['path']
    yaml_path = os.path.join(dataset_path, config['dataset']['yaml'])
    
    print("\n" + "="*60)
    print("Validating Model")
    print("="*60)
    
    results = model.val(
        data=yaml_path,
        imgsz=config['inference']['imgsz'],
        batch=config['training']['batch'],
        workers=0,
        conf=config['inference']['conf_thres'],
        iou=config['inference']['iou_thres'],
        save_json=True,
        plots=True,
    )
    
    print(f"\nValidation Results:")
    # Handle numpy arrays
    map50_95 = float(results.box.map) if np.isscalar(results.box.map) else float(np.mean(results.box.map))
    map50 = float(results.box.map50) if np.isscalar(results.box.map50) else float(np.mean(results.box.map50))
    
    if hasattr(results.box.p, '__len__') and len(results.box.p) > 1:
        precision = float(np.mean(results.box.p))
    else:
        precision = float(results.box.p)
    
    if hasattr(results.box.r, '__len__') and len(results.box.r) > 1:
        recall = float(np.mean(results.box.r))
    else:
        recall = float(results.box.r)
    
    print(f"mAP50-95: {map50_95:.4f}")
    print(f"mAP50: {map50:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")


def main():
    """Main training pipeline."""
    start_time = time.time()
    
    # Check GPU
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
        print(f"CUDA memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Load config
    config = load_config()
    
    # Get model
    model = get_model(config)
    
    # Train
    train_model(model, config)
    
    # Validate
    validate_model(model, config)
    
    # Print training time
    elapsed_time = time.time() - start_time
    hours, minutes = int(elapsed_time // 3600), int((elapsed_time % 3600) // 60)
    print(f"\nTotal training time: {hours}h {minutes}m")
    print("="*60)


if __name__ == "__main__":
    main()
