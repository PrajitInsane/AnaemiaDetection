#!/usr/bin/env python3
"""
Two-Stage RBC Detection Pipeline Setup
Stage 1: YOLO Detection (full images)
Stage 2: ResNet Classification (cropped cells)
"""

import os
import shutil
from pathlib import Path

def setup_two_stage_pipeline():
    """Setup data structure for two-stage approach"""
    
    base_path = Path("/home/b220467cs/FinalYearProject")
    
    # Stage 1: YOLO Detection Dataset
    print("\n" + "="*70)
    print("STAGE 1: YOLO DETECTION DATASET SETUP")
    print("="*70)
    
    yolo_train_dir = base_path / "data_two_stage" / "yolo_detection"
    yolo_train_dir.mkdir(parents=True, exist_ok=True)
    
    # Check available YOLO data
    chula_images = base_path / "Chula-RBC-12-Dataset-main" / "Dataset"
    chula_labels = base_path / "Chula-RBC-12-Dataset-main" / "YOLO_LABELS"
    current_dataset_images = base_path / "dataset" / "images" / "train"
    current_dataset_labels = base_path / "dataset" / "labels" / "train"
    
    print(f"\n📊 YOLO Data Sources:")
    
    # Count Chula data
    chula_img_count = len(list(chula_images.glob("*.jpg"))) if chula_images.exists() else 0
    chula_lbl_count = len(list(chula_labels.glob("*.txt"))) if chula_labels.exists() else 0
    print(f"  Chula Dataset: {chula_img_count} images, {chula_lbl_count} labels")
    
    # Count current data
    current_img_count = len(list(current_dataset_images.glob("*.jpg"))) if current_dataset_images.exists() else 0
    current_lbl_count = len(list(current_dataset_labels.glob("*.txt"))) if current_dataset_labels.exists() else 0
    print(f"  Current Dataset: {current_img_count} images, {current_lbl_count} labels")
    
    total_train = chula_img_count + current_img_count
    print(f"  Total available: {total_train} images ({'recommended for detection' if total_train > 500 else 'use what you have'})")
    
    # Stage 2: ResNet Classification Dataset
    print(f"\n" + "="*70)
    print("STAGE 2: RESNET CLASSIFICATION DATASET SETUP")
    print("="*70)
    
    resnet_dir = base_path / "data_two_stage" / "resnet_classification"
    resnet_dir.mkdir(parents=True, exist_ok=True)
    
    zenodo_path = base_path / "zenodo_dataset"
    print(f"\n📊 Classification Data Sources:")
    print(f"  Zenodo cropped cells: {zenodo_path}")
    print(f"    Status: {'✅ Ready to download' if not zenodo_path.exists() else '✅ Already downloaded'}")
    
    # Create structure
    print(f"\n" + "="*70)
    print("📁 DATA STRUCTURE CREATED")
    print("="*70)
    
    print(f"""
├── data_two_stage/
    ├── yolo_detection/
    │   ├── images/
    │   │   ├── train/     ← {total_train} images (Chula + current)
    │   │   └── val/       ← Validation set
    │   └── labels/
    │       ├── train/     ← {total_train} labels
    │       └── val/       ← Validation labels
    │
    └── resnet_classification/
        ├── train/        ← Cropped cells (Zenodo)
        ├── val/
        └── test/

Next steps:
1. Download Zenodo dataset: python download_zenodo_structured.py
2. Train Stage 1 YOLO: ./run_docker.sh train (with combined data)
3. Train Stage 2 ResNet: python train_resnet_classifier.py
4. Run pipeline: python predict_two_stage.py --input dataset/images/val
""")
    
    print(f"\n{'='*70}")
    print("⚠️  IMPORTANT: You need to manually:")
    print("  1. Download Zenodo RBC.rar from https://zenodo.org/records/14936017")
    print("  2. Extract and organize it in zenodo_dataset/")
    print("  3. Run: python prepare_two_stage_data.py")
    print(f"{'='*70}\n")

if __name__ == "__main__":
    setup_two_stage_pipeline()
