#!/usr/bin/env python3
"""
Organize cropped RBC cells into class-based directories for classification training
FIXED: Extracts actual class label from the original Label files, NOT from filename
"""

import os
import shutil
from pathlib import Path
from collections import defaultdict, Counter

# RBC class mapping (from Chula-RBC-12-Dataset README)
RBC_CLASSES = {
    0: "Normal",
    1: "Macrocyte",
    2: "Microcyte",
    3: "Spherocyte",
    4: "Target Cell",
    5: "Stomatocyte",
    6: "Ovalocyte",
    7: "Teardrop",
    8: "Burr cell",
    9: "Schistocyte",
    10: "uncategorised",
    11: "Hypochromia",
    12: "Elliptocyte"
}

def extract_cell_label_from_label_file(label_file_path: Path, cell_index: int) -> int:
    """
    Extract the RBC class from a label file.
    Each line in label file is: x y class_type
    We need to find the cell at the given index.
    """
    if not label_file_path.exists():
        return None
    
    with open(label_file_path, 'r') as f:
        lines = f.readlines()
    
    # Get the class for the cell at cell_index
    if cell_index < len(lines):
        parts = lines[cell_index].strip().split()
        if len(parts) >= 3:
            return int(parts[2])  # Class is the 3rd value
    
    return None


def organize_classification_data():
    """Organize cropped cells using correct class labels from original dataset"""
    
    base_path = Path("/home/b220467cs/FinalYearProject")
    
    # Source: cropped cells from two-stage pipeline
    src_train_dir = base_path / "chula_crops_split" / "train" / "unlabeled"
    src_val_dir = base_path / "chula_crops_split" / "val" / "unlabeled"
    
    # Label source: Chula dataset labels
    label_dir = base_path / "Chula-RBC-12-Dataset-main" / "Label"
    
    # Destination: organized by class
    dest_base = base_path / "data_two_stage" / "resnet_classification"
    
    print("="*70)
    print("ORGANIZING CLASSIFICATION DATA BY CLASS (FIXED)")
    print("="*70)
    
    if not src_train_dir.exists():
        print(f"❌ Training source not found: {src_train_dir}")
        return
    
    if not src_val_dir.exists():
        print(f"❌ Validation source not found: {src_val_dir}")
        return
    
    if not label_dir.exists():
        print(f"❌ Label directory not found: {label_dir}")
        return
    
    print(f"\n📖 Available RBC classes:")
    for idx, name in RBC_CLASSES.items():
        print(f"   {idx}: {name}")
    
    def organize_split(src_dir, dst_prefix):
        """Organize images from split into class subdirectories"""
        
        print(f"\n📂 Processing {dst_prefix}...")
        
        if not src_dir.exists():
            print(f"   ⚠️  Source not found: {src_dir}")
            return 0, {}
        
        images = sorted(src_dir.glob("*.jpg"))
        class_counts = Counter()
        unmatched = []
        
        for img in images:
            # Filename format: imageID_cellIndex.jpg (e.g., "100_0.jpg")
            parts = img.stem.split("_")
            if len(parts) < 2:
                print(f"   ⚠️  Skipping invalid filename: {img.name}")
                continue
            
            image_id = parts[0]
            cell_index = int(parts[1])
            
            # Look up the actual class from label file
            label_file = label_dir / f"{image_id}.txt"
            rbc_class = extract_cell_label_from_label_file(label_file, cell_index)
            
            if rbc_class is None:
                unmatched.append(img.name)
                continue
            
            # Get class name
            class_name = RBC_CLASSES.get(rbc_class, f"class_{rbc_class}")
            
            # Create class directory
            class_dir = dest_base / dst_prefix / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            
            # Copy file
            dst_path = class_dir / img.name
            if not dst_path.exists():
                shutil.copy2(img, dst_path)
            
            class_counts[class_name] += 1
        
        # Print summary
        print(f"   ✅ Organized into {len(class_counts)} classes:")
        total = 0
        for class_name in sorted(class_counts.keys()):
            count = class_counts[class_name]
            total += count
            print(f"      {class_name}: {count:4d} images")
        
        print(f"   📊 Total: {total} images")
        
        if unmatched:
            print(f"   ⚠️  Could not match {len(unmatched)} images (no label found)")
        
        return total, class_counts
    
    # Organize both splits
    train_count, train_classes = organize_split(src_train_dir, "train")
    val_count, val_classes = organize_split(src_val_dir, "val")
    
    # Verify and report
    print("\n" + "="*70)
    print("✅ ORGANIZATION COMPLETE (FIXED)")
    print("="*70)
    print(f"Training:   {train_count} images")
    print(f"Validation: {val_count} images")
    print(f"Output:     {dest_base}")
    print("\nNew directory structure:")
    print(f"  data_two_stage/resnet_classification/")
    print(f"    ├── train/")
    print(f"    │   ├── Normal/")
    print(f"    │   ├── Spherocyte/")
    print(f"    │   ├── Burr cell/")
    print(f"    │   └── ...")
    print(f"    └── val/")
    print(f"        └── ...")
    print("="*70)


if __name__ == "__main__":
    organize_classification_data()
