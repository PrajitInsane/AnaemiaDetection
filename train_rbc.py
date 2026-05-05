#!/usr/bin/env python3
"""
RBC Detection Training (YOLOv8x - Detection ONLY)

Goal:
- Detect ALL RBC cells (single class)
- No classification inside YOLO
- EfficientNet will handle classification later

Output:
- best.pt → used for bounding boxes
"""

import os
import yaml
import time
import torch
import numpy as np
from ultralytics import YOLO
from datetime import datetime


# -------- LOAD CONFIG --------
def load_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


# -------- INIT MODEL --------
def get_model(config):
    model_name = config["model"]["name"]

    print(f"\nLoading model: {model_name}")
    model = YOLO(model_name)

    return model


# -------- TRAIN --------
def train_model(model, config):

    dataset_path = config["dataset"]["path"]
    yaml_path = os.path.join(dataset_path, config["dataset"]["yaml"])

    train_cfg = config["training"]

    print("\n" + "="*60)
    print("🚀 TRAINING YOLO DETECTOR (RBC ONLY)")
    print("="*60)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    project = config["output"]["project"]
    name = f"{config['output']['name']}_{timestamp}"

    results = model.train(

        # -------- DATA --------
        data=yaml_path,

        # -------- CORE --------
        imgsz=config["model"]["imgsz"],
        epochs=train_cfg["epochs"],
        batch=train_cfg["batch"],
        patience=train_cfg["patience"],

        # -------- SINGLE CLASS (CRITICAL) --------
        single_cls=True,

        # -------- OPTIMIZER --------
        optimizer=train_cfg["optimizer"],
        lr0=train_cfg["lr0"],
        lrf=train_cfg["lrf"],
        momentum=train_cfg["momentum"],
        weight_decay=train_cfg["weight_decay"],
        warmup_epochs=train_cfg["warmup_epochs"],

        # -------- LOSS --------
        box=train_cfg["box"],
        cls=0.5,   # 🔥 reduce classification importance
        dfl=train_cfg["dfl"],

        # -------- AUGMENTATION --------
        hsv_h=config["augmentation"]["hsv_h"],
        hsv_s=config["augmentation"]["hsv_s"],
        hsv_v=config["augmentation"]["hsv_v"],
        degrees=config["augmentation"]["degrees"],
        translate=config["augmentation"]["translate"],
        scale=config["augmentation"]["scale"],
        shear=config["augmentation"]["shear"],
        fliplr=config["augmentation"]["fliplr"],
        flipud=config["augmentation"]["flipud"],
        mosaic=config["augmentation"]["mosaic"],
        mixup=config["augmentation"]["mixup"],

        # -------- PERFORMANCE --------
        close_mosaic=train_cfg["close_mosaic"],
        amp=train_cfg["amp"],
        workers=train_cfg.get("workers", 4),

        # -------- OUTPUT --------
        project=project,
        name=name,
        save=True,
        save_period=config["output"]["save_period"],
        plots=config["output"]["plots"],

        # -------- DEVICE --------
        device=config["model"]["device"],

        verbose=True,
    )

    print("\n✅ Training Complete")

    # -------- METRICS --------
    metrics = results.box

    map50_95 = float(metrics.map)
    map50 = float(metrics.map50)
    precision = float(metrics.p.mean())
    recall = float(metrics.r.mean())

    print("\n📊 FINAL METRICS")
    print(f"mAP50-95: {map50_95:.4f}")
    print(f"mAP50: {map50:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")

    return os.path.join(project, name)


# -------- VALIDATE --------
def validate_model(model, config):

    dataset_path = config["dataset"]["path"]
    yaml_path = os.path.join(dataset_path, config["dataset"]["yaml"])

    print("\n🔍 Running Validation...")

    results = model.val(
        data=yaml_path,
        imgsz=config["model"]["imgsz"],
        conf=config["inference"]["conf_thres"],
        iou=config["inference"]["iou_thres"],
        batch=config["training"]["batch"],
        device=config["model"]["device"],
        plots=True
    )

    metrics = results.box

    print("\n📊 VALIDATION METRICS")
    print(f"mAP50-95: {float(metrics.map):.4f}")
    print(f"mAP50: {float(metrics.map50):.4f}")
    print(f"Precision: {float(metrics.p.mean()):.4f}")
    print(f"Recall: {float(metrics.r.mean()):.4f}")


# -------- MAIN --------
def main():

    start_time = time.time()

    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    config = load_config()

    model = get_model(config)

    save_dir = train_model(model, config)

    validate_model(model, config)

    elapsed = time.time() - start_time
    print(f"\n⏱ Total time: {elapsed/3600:.2f} hours")

    print("\n🔥 FINAL OUTPUT:")
    print(f"Best weights: {save_dir}/weights/best.pt")


if __name__ == "__main__":
    main()