#!/usr/bin/env python3
"""
RBC Cell Segmentation - Prediction Script
==========================================
Detects and marks ALL RBC cells in images with:
- Bounding boxes
- Class labels
- Confidence scores (2 decimal places)
- Instance segmentation masks

Usage:
    # Process entire folder
    python predict_rbc.py --input path/to/folder --output output/predictions
    
    # Process single image
    python predict_rbc.py --input path/to/image.jpg --output output/predictions
    
    # With Docker
    docker-compose run predict               # Process entire val folder
    docker-compose run predict-single         # Process single image (4.jpg)
    docker-compose run predict-test           # Process test_unlabeled folder
"""

import os
import argparse
import yaml
import cv2
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from tqdm import tqdm
from collections import defaultdict
from ultralytics import YOLO
import matplotlib.pyplot as plt
import matplotlib.patches as patches


def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """
    Compute Intersection over Union (IoU) between two boxes.
    
    Args:
        box1: [x1, y1, x2, y2]
        box2: [x1, y1, x2, y2]
    
    Returns:
        IoU score
    """
    # Get coordinates
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    # Intersection area
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i < x1_i or y2_i < y1_i:
        return 0.0
    
    intersection = (x2_i - x1_i) * (y2_i - y1_i)
    
    # Union area
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union = area1 + area2 - intersection
    
    if union == 0:
        return 0.0
    
    return intersection / union


def soft_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.25,
    sigma: float = 0.5,
    score_threshold: float = 0.01,
) -> tuple:
    """
    Soft-NMS implementation for handling overlapping detections.
    
    Instead of completely removing overlapping detections, Soft-NMS
    reduces the scores of overlapping boxes based on their IoU.
    This is particularly useful for RBC cells which often overlap.
    
    Args:
        boxes: Array of boxes [N, 4] with format [x1, y1, x2, y2]
        scores: Array of confidence scores [N]
        iou_threshold: IoU threshold for considering overlap
        sigma: Gaussian kernel parameter for score decay
        score_threshold: Minimum score to keep
    
    Returns:
        Tuple of (filtered_boxes, filtered_scores, keep_indices)
    """
    if boxes is None or len(boxes) == 0:
        return boxes, scores, np.arange(len(scores))
    
    if scores is None or len(scores) == 0:
        return boxes, scores, np.arange(len(boxes))
    
    # Convert to numpy arrays if not already
    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    
    # Number of boxes
    N = len(boxes)
    
    if N == 0:
        return boxes, scores, np.array([])
    
    # Initialize indices
    indices = np.arange(N)
    
    # Copy scores for modification
    modified_scores = scores.copy()
    
    # Soft-NMS algorithm
    while True:
        # Find box with highest score
        max_idx = np.argmax(modified_scores)
        max_score = modified_scores[max_idx]
        
        # Stop if score is below threshold
        if max_score < score_threshold:
            break
        
        # Get the box with highest score
        max_box = boxes[max_idx]
        
        # Calculate IoU with all other boxes
        ious = np.zeros(N)
        for i in range(N):
            if i != max_idx:
                ious[i] = compute_iou(max_box, boxes[i])
        
        # Apply Gaussian decay: score = score * exp(-(iou^2)/sigma)
        # Only apply to boxes with IoU > threshold
        decay = np.exp(-(ious ** 2) / sigma)
        mask = ious > iou_threshold
        
        # Update scores (only for overlapping boxes)
        modified_scores[mask] *= decay[mask]
        
        # Set the max score to -1 so it's not selected again
        modified_scores[max_idx] = -1
        
        # If all remaining scores are below threshold, break
        if np.max(modified_scores) < score_threshold:
            break
    
    # Get indices of boxes that remain above threshold
    keep_mask = scores >= score_threshold
    keep_indices = indices[keep_mask]
    
    # Sort by score (descending)
    sorted_order = np.argsort(-scores[keep_indices])
    keep_indices = keep_indices[sorted_order]
    
    return boxes[keep_indices], scores[keep_indices], keep_indices


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def get_class_colors(config: dict) -> dict:
    """Get BGR colors for each class."""
    colors = config.get('colors', {})
    return {k: tuple(v) for k, v in colors.items()}


def get_class_names(config: dict) -> dict:
    """Get class names from config."""
    return config.get('class_names', {})


def find_best_model(model_dir: str = "runs/segment") -> str:
    """Find the best trained model weights."""
    if not os.path.exists(model_dir):
        return None
    
    # Look for best.pt in subdirectories
    for root, dirs, files in os.walk(model_dir):
        for file in files:
            if file == 'best.pt':
                return os.path.join(root, file)
    
    # Default to pretrained if no trained model found
    return "yolov8x-seg.pt"


def load_model(model_path: str = None, config: dict = None) -> YOLO:
    """Load the segmentation model."""
    if model_path is None:
        model_path = find_best_model()
    
    print(f"Loading model: {model_path}")
    model = YOLO(model_path)
    
    return model


# ============================================================================
# ADVANCED DETECTION FUNCTIONS FOR MAXIMUM CELL COVERAGE
# ============================================================================

def clip_masks_to_bboxes(
    masks: np.ndarray,
    boxes: np.ndarray,
    orig_h: int,
    orig_w: int,
) -> np.ndarray:
    """
    Clip masks to their bounding box regions to prevent mask overflow.
    
    Args:
        masks: Array of masks (num_masks, h, w)
        boxes: Array of bounding boxes [x1, y1, x2, y2]
        orig_h: Original image height
        orig_w: Original image width
    
    Returns:
        Clipped masks array
    """
    if masks is None or len(masks) == 0:
        return masks
    
    num_masks = len(masks)
    clipped_masks = []
    
    for i in range(num_masks):
        mask = masks[i].copy()
        
        if i < len(boxes):
            x1, y1, x2, y2 = boxes[i].astype(int)
            
            # Create binary mask
            binary_mask = (mask > 0.5).astype(np.uint8)
            
            # Create zero mask of full size
            full_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
            
            # Only keep the portion within the bounding box
            clip_h = min(y2 - y1, mask.shape[0])
            clip_w = min(x2 - x1, mask.shape[1])
            
            if clip_h > 0 and clip_w > 0:
                # Resize cropped portion if needed
                if mask.shape[0] != orig_h or mask.shape[1] != orig_w:
                    resized = cv2.resize(mask.astype(np.float32), (orig_w, orig_h), 
                                        interpolation=cv2.INTER_NEAREST)
                    binary_mask = (resized > 0.5).astype(np.uint8)
                
                full_mask[:] = binary_mask
                
                # Zero out everything outside bbox
                full_mask[:y1, :] = 0
                full_mask[y2:, :] = 0
                full_mask[:, :x1] = 0
                full_mask[:, x2:] = 0
                
                clipped_masks.append(full_mask)
            else:
                clipped_masks.append(full_mask)
        else:
            clipped_masks.append(mask)
    
    return np.array(clipped_masks) if clipped_masks else masks


def resolve_overlapping_masks(
    masks: np.ndarray,
    boxes: np.ndarray,
    confidences: np.ndarray,
) -> tuple:
    """
    Resolve overlapping mask regions by assigning each pixel to the 
    highest confidence detection using vectorized operations.
    
    Args:
        masks: Array of masks (num_masks, h, w)
        boxes: Array of bounding boxes
        confidences: Array of confidence scores
    
    Returns:
        Tuple of (resolved_masks, assignment_map)
    """
    if masks is None or len(masks) == 0:
        return masks, None
    
    num_masks = len(masks)
    h, w = masks[0].shape if len(masks) > 0 else (0, 0)
    
    if h == 0 or w == 0:
        return masks, None
    
    # Stack all masks into a single 3D array (num_masks, h, w)
    masks_stack = np.stack([(masks[i] > 0.5).astype(np.float32) for i in range(num_masks)], axis=0)
    
    # Create confidence map: each pixel gets the confidence of its mask
    # Shape: (num_masks, h, w) -> broadcast confidences
    conf_3d = confidences[:, np.newaxis, np.newaxis]  # (num_masks, 1, 1)
    
    # Multiply masks by confidence scores
    weighted_masks = masks_stack * conf_3d  # (num_masks, h, w)
    
    # Find the argmax for each pixel - which detection has highest confidence
    # This is fully vectorized!
    assignment_map = np.argmax(weighted_masks, axis=0)  # (h, w)
    
    # Create resolved masks (one mask per detection, no overlap)
    resolved_masks = []
    for i in range(num_masks):
        resolved_masks.append((assignment_map == i).astype(np.uint8))
    
    return np.array(resolved_masks), assignment_map


def boost_confidence(
    confidences: np.ndarray,
    masks: np.ndarray,
    boxes: np.ndarray,
    config: dict,
) -> np.ndarray:
    """
    Boost confidence scores based on mask quality metrics.
    
    Args:
        confidences: Original confidence scores
        masks: Detection masks
        boxes: Bounding boxes
        config: Configuration dictionary
    
    Returns:
        Boosted confidence scores
    """
    if confidences is None or len(confidences) == 0:
        return confidences
    
    boost_config = config.get('inference', {}).get('confidence_boost', {})
    if not boost_config.get('enabled', False):
        return confidences
    
    boosted = confidences.copy()
    max_boost = boost_config.get('max_boost', 1.5)
    min_fill_ratio = boost_config.get('min_fill_ratio', 0.3)
    
    for i in range(len(confidences)):
        if i >= len(masks) or i >= len(boxes):
            continue
        
        mask = masks[i]
        box = boxes[i]
        
        # Calculate mask area within bbox
        mask_binary = (mask > 0.5).astype(np.uint8)
        mask_area = np.sum(mask_binary)
        
        # Calculate bbox area
        bbox_area = (box[2] - box[0]) * (box[3] - box[1])
        
        if bbox_area > 0:
            fill_ratio = mask_area / bbox_area
            
            # Boost if fill ratio is good
            if fill_ratio >= min_fill_ratio:
                # Linear boost based on fill ratio
                boost_factor = 1.0 + (fill_ratio - min_fill_ratio) / (1.0 - min_fill_ratio) * (max_boost - 1.0)
                boosted[i] = min(confidences[i] * boost_factor, 0.95)
    
    return boosted


def multi_scale_inference(
    model: YOLO,
    image: np.ndarray,
    config: dict,
) -> list:
    """
    Run inference at multiple scales and merge results.
    
    Args:
        model: YOLO model
        image: Input image
        config: Configuration dictionary
    
    Returns:
        List of results from each scale
    """
    multi_scale_config = config.get('inference', {}).get('multi_scale', {})
    
    if not multi_scale_config.get('enabled', False):
        # Single scale - run once
        inference_config = config['inference']
        results = model(
            image,
            imgsz=inference_config['imgsz'],
            conf=inference_config['conf_thres'],
            iou=inference_config['iou_thres'],
            max_det=inference_config['max_det'],
            agnostic_nms=inference_config['agnostic_nms'],
            retina_masks=inference_config['retina_masks'],
            verbose=False,
        )
        return results
    
    scales = multi_scale_config.get('scales', [640, 896, 1280])
    orig_imgsz = config['inference']['imgsz']
    
    all_results = []
    
    for scale in scales:
        try:
            results = model(
                image,
                imgsz=scale,
                conf=config['inference']['conf_thres'],
                iou=config['inference']['iou_thres'],
                max_det=config['inference']['max_det'],
                agnostic_nms=config['inference']['agnostic_nms'],
                retina_masks=config['inference']['retina_masks'],
                verbose=False,
            )
            all_results.extend(results)
        except Exception as e:
            print(f"Warning: Multi-scale inference failed for scale {scale}: {e}")
            continue
    
    return all_results


def merge_multi_scale_results(
    all_results: list,
    orig_h: int,
    orig_w: int,
    config: dict,
) -> tuple:
    """
    Merge results from multiple scales into unified detections.
    
    Args:
        all_results: List of results from different scales
        orig_h: Original image height
        orig_w: Original image width
        config: Configuration dictionary
    
    Returns:
        Tuple of (boxes, classes, confidences, masks)
    """
    if not all_results:
        return np.array([]), np.array([]), np.array([]), None
    
    all_boxes = []
    all_classes = []
    all_confidences = []
    all_masks = []
    
    for results in all_results:
        if results.boxes is None:
            continue
        
        # Get boxes - ensure 2D array
        boxes = results.boxes.xyxy.cpu().numpy()
        if boxes.ndim == 1:
            boxes = boxes.reshape(1, -1)
        all_boxes.append(boxes)
        
        # Get classes - ensure 1D array
        classes = results.boxes.cls.cpu().numpy()
        if classes.ndim == 0:
            classes = classes.reshape(1)
        all_classes.append(classes)
        
        # Get confidences - ensure 1D array
        confs = results.boxes.conf.cpu().numpy()
        if confs.ndim == 0:
            confs = confs.reshape(1)
        all_confidences.append(confs)
        
        # Get and resize masks
        if results.masks is not None:
            masks = results.masks.data.cpu().numpy()
            for mask in masks:
                mask_resized = cv2.resize(
                    mask.astype(np.float32),
                    (orig_w, orig_h),
                    interpolation=cv2.INTER_NEAREST
                )
                all_masks.append(mask_resized)
    
    if not all_boxes:
        return np.array([]), np.array([]), np.array([]), None
    
    # Concatenate all - ensure proper shapes
    if all_boxes:
        boxes = np.vstack(all_boxes)
        if boxes.ndim == 1:
            boxes = boxes.reshape(1, -1)
    else:
        boxes = np.array([]).reshape(0, 4)
    
    if all_classes:
        classes = np.concatenate(all_classes)
    else:
        classes = np.array([])
    
    if all_confidences:
        confidences = np.concatenate(all_confidences)
    else:
        confidences = np.array([])
    
    if all_masks:
        masks = np.array(all_masks)
    else:
        masks = None
    
    # Apply NMS - use Soft-NMS for better handling of overlapping RBCs
    if len(boxes) > 0 and len(boxes.shape) == 2 and boxes.shape[0] > 0:
        # Try to use Soft-NMS first
        use_soft_nms = config.get('inference', {}).get('soft_nms', True)
        
        if use_soft_nms:
            # Use custom Soft-NMS for overlapping RBC detection
            try:
                # Ensure proper shapes
                if boxes.shape[1] != 4:
                    print(f"Warning: Unexpected boxes shape {boxes.shape}, expected (N, 4)")
                    return np.array([]), np.array([]), np.array([]), None

                if confidences.ndim == 0:
                    confidences = np.array([confidences])
                if classes.ndim == 0:
                    classes = np.array([classes])

                # Flatten if needed
                if confidences.ndim > 1:
                    confidences = confidences.flatten()
                if classes.ndim > 1:
                    classes = classes.flatten()

                # Apply Soft-NMS
                iou_thres = config.get('inference', {}).get('iou_thres', 0.25)
                boxes, confidences, keep_indices = soft_nms(
                    boxes, confidences, 
                    iou_threshold=iou_thres,
                    sigma=0.5,
                    score_threshold=config.get('inference', {}).get('conf_thres', 0.15)
                )
                
                # Convert to numpy array
                keep_indices = np.array(keep_indices) if len(keep_indices) > 0 else np.array([])

                # Filter detections
                if len(keep_indices) > 0:
                    boxes = boxes[keep_indices] if len(boxes) > 0 else boxes
                    classes = classes[keep_indices] if len(classes) > 0 else classes
                    confidences = confidences[keep_indices] if len(confidences) > 0 else confidences

                    if masks is not None and len(keep_indices) > 0:
                        masks = masks[keep_indices]
                        
            except Exception as e:
                print(f"Warning: Soft-NMS failed: {e}, falling back to Hard NMS")
                use_soft_nms = False
        
        if not use_soft_nms:
            # Fallback to torchvision Hard NMS
            try:
                from torchvision.ops import nms as torchvision_nms

                # Ensure proper shapes
                if boxes.shape[1] != 4:
                    print(f"Warning: Unexpected boxes shape {boxes.shape}, expected (N, 4)")
                    return np.array([]), np.array([]), np.array([]), None

                if confidences.ndim == 0:
                    confidences = np.array([confidences])
                if classes.ndim == 0:
                    classes = np.array([classes])

                # Flatten if needed
                if confidences.ndim > 1:
                    confidences = confidences.flatten()
                if classes.ndim > 1:
                    classes = classes.flatten()

                # Convert to tensors for NMS
                boxes_tensor = torch.from_numpy(boxes.astype(np.float32))
                scores_tensor = torch.from_numpy(confidences.astype(np.float32))

                # Apply torchvision NMS
                iou_thres = config.get('inference', {}).get('iou_thres', 0.25)
                keep_indices = torchvision_nms(boxes_tensor, scores_tensor, iou_thres)
                keep_indices = keep_indices.numpy()

                # Filter detections
                if len(keep_indices) > 0:
                    boxes = boxes[keep_indices]
                    classes = classes[keep_indices]
                    confidences = confidences[keep_indices]

                    if masks is not None and len(keep_indices) > 0:
                        masks = masks[keep_indices]
                        
            except ImportError:
                # torchvision not available, skip NMS
                print("Warning: torchvision not available, skipping NMS")
            except Exception as e:
                print(f"Warning: NMS failed: {e}")
    
    return boxes, classes, confidences, masks


def secondary_detection_pass(
    model: YOLO,
    image: np.ndarray,
    boxes: np.ndarray,
    masks: np.ndarray,
    confidences: np.ndarray,
    classes: np.ndarray,
    config: dict,
    orig_h: int,
    orig_w: int,
) -> tuple:
    """
    Run a second detection pass to find cells missed in the first pass.
    
    Args:
        model: YOLO model
        image: Input image
        boxes: First pass bounding boxes
        masks: First pass masks
        confidences: First pass confidences
        classes: First pass class labels
        config: Configuration dictionary
        orig_h: Original image height
        orig_w: Original image width
    
    Returns:
        Tuple of (all_boxes, all_classes, all_confidences, all_masks) including second pass
    """
    secondary_config = config.get('inference', {}).get('secondary_pass', {})
    
    if not secondary_config.get('enabled', False):
        return boxes, confidences, masks
    
    # Calculate coverage map
    coverage_threshold = secondary_config.get('coverage_threshold', 0.3)
    
    if len(boxes) == 0:
        # No detections from first pass, run second pass with very low threshold
        sec_conf_thres = secondary_config.get('conf_thres', 0.03)
        results = model(
            image,
            imgsz=config['inference']['imgsz'],
            conf=sec_conf_thres,
            iou=secondary_config.get('iou_thres', 0.15),
            max_det=config['inference']['max_det'],
            agnostic_nms=True,
            retina_masks=False,
            verbose=False,
        )[0]
        
        if results.boxes is None:
            return boxes, classes, confidences, masks
        
        new_boxes = results.boxes.xyxy.cpu().numpy()
        new_confidences = results.boxes.conf.cpu().numpy()
        new_classes = results.boxes.cls.cpu().numpy()
        
        if results.masks is not None:
            new_masks = results.masks.data.cpu().numpy()
            resized_masks = []
            for mask in new_masks:
                resized_masks.append(cv2.resize(
                    mask.astype(np.float32),
                    (orig_w, orig_h),
                    interpolation=cv2.INTER_NEAREST
                ))
            new_masks = np.array(resized_masks)
        else:
            new_masks = None
        
        return new_boxes, new_confidences, new_masks
    
    # Create coverage map using masks (more accurate than just boxes)
    if masks is not None and len(masks) > 0:
        # Use actual mask coverage instead of just boxes
        coverage = np.zeros((orig_h, orig_w), dtype=np.float32)
        for i in range(len(masks)):
            # Use bounding box to limit the region we check
            if i < len(boxes):
                x1, y1, x2, y2 = boxes[i].astype(int)
                # Ensure within bounds
                x1, x2 = max(0, x1), min(orig_w, x2)
                y1, y2 = max(0, y1), min(orig_h, y2)
                if x2 > x1 and y2 > y1:
                    # Add mask region to coverage
                    roi = masks[i, y1:y2, x1:x2]
                    coverage[y1:y2, x1:x2] = np.maximum(coverage[y1:y2, x1:x2], (roi > 0.5).astype(np.float32))
    else:
        # Fallback to box-based coverage
        coverage = np.zeros((orig_h, orig_w), dtype=np.float32)
        for i in range(len(boxes)):
            x1, y1, x2, y2 = boxes[i].astype(int)
            x1, x2 = max(0, x1), min(orig_w, x2)
            y1, y2 = max(0, y1), min(orig_h, y2)
            if x2 > x1 and y2 > y1:
                coverage[y1:y2, x1:x2] = 1.0

    # Find uncovered regions with potential cells
    # Look for high-intensity regions in the image that aren't covered
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_float = gray.astype(np.float32) / 255.0

    # Apply threshold to find potential cell regions
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Find contours in uncovered regions
    uncovered_thresh = thresh.copy()
    uncovered_thresh[coverage > 0] = 0

    contours, _ = cv2.findContours(uncovered_thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Create regions for second pass
    significant_contours = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area > 100:  # Minimum area threshold
            x, y, w, h = cv2.boundingRect(contour)
            if w > 10 and h > 10:  # Minimum size
                significant_contours.append((x, y, w, h))

    if len(significant_contours) == 0:
        # Even without contours, run second pass with very low threshold to catch missed cells
        # This ensures we don't miss cells that weren't captured by contour detection
        pass
    else:
        # Only skip if no significant contours AND coverage is already high
        total_coverage = np.sum(coverage > 0) / (orig_h * orig_w)
        if total_coverage > 0.9:  # If >90% covered, skip second pass
            return boxes, classes, confidences, masks
    
    # Run second pass on entire image with very low threshold
    sec_conf_thres = secondary_config.get('conf_thres', 0.03)
    results = model(
        image,
        imgsz=config['inference']['imgsz'],
        conf=sec_conf_thres,
        iou=secondary_config.get('iou_thres', 0.15),
        max_det=config['inference']['max_det'],
        agnostic_nms=True,
        retina_masks=False,
        verbose=False,
    )[0]
    
    if results.boxes is None:
        return boxes, classes, confidences, masks
    
    new_boxes = results.boxes.xyxy.cpu().numpy()
    new_confidences = results.boxes.conf.cpu().numpy()
    new_classes = results.boxes.cls.cpu().numpy()
    
    if results.masks is not None:
        new_masks_data = results.masks.data.cpu().numpy()
        resized_masks = []
        for mask in new_masks_data:
            resized_masks.append(cv2.resize(
                mask.astype(np.float32),
                (orig_w, orig_h),
                interpolation=cv2.INTER_NEAREST
            ))
        new_masks = np.array(resized_masks)
    else:
        new_masks = None
    
    # Filter to only keep detections that overlap with uncovered regions
    keep_indices = []
    for i in range(len(new_boxes)):
        x1, y1, x2, y2 = new_boxes[i].astype(int)
        
        # Check if this detection is significantly in uncovered region
        roi = coverage[y1:y2, x1:x2] if y2 > y1 and x2 > x1 else np.array([])
        if len(roi) > 0:
            uncovered_ratio = np.sum(roi < 0.5) / roi.size
            if uncovered_ratio > coverage_threshold:
                keep_indices.append(i)
    
    if len(keep_indices) == 0:
        return boxes, classes, confidences, masks
    
    new_boxes = new_boxes[keep_indices]
    new_confidences = new_confidences[keep_indices]
    new_classes = new_classes[keep_indices]
    
    if new_masks is not None:
        new_masks = new_masks[keep_indices]
    
    # Merge first and second pass results
    all_boxes = np.vstack([boxes, new_boxes]) if len(boxes) > 0 else new_boxes
    all_confidences = np.concatenate([confidences, new_confidences]) if len(confidences) > 0 else new_confidences
    all_classes = np.concatenate([classes, new_classes]) if len(classes) > 0 else new_classes
    
    if masks is not None and new_masks is not None:
        all_masks = np.vstack([masks, new_masks])
    elif new_masks is not None:
        all_masks = new_masks
    else:
        all_masks = masks
    
    # Final NMS to remove duplicates - use Soft-NMS for overlapping RBCs
    if len(all_boxes) > 0 and len(all_boxes.shape) == 2 and all_boxes.shape[0] > 0:
        use_soft_nms = config.get('inference', {}).get('soft_nms', True)
        
        if use_soft_nms:
            try:
                # Ensure proper shapes
                if all_boxes.shape[1] != 4:
                    print(f"Warning: Unexpected all_boxes shape {all_boxes.shape}, expected (N, 4)")
                    return boxes, classes, confidences, masks

                if all_confidences.ndim == 0:
                    all_confidences = np.array([all_confidences])
                if all_classes.ndim == 0:
                    all_classes = np.array([all_classes])

                # Flatten if needed
                if all_confidences.ndim > 1:
                    all_confidences = all_confidences.flatten()
                if all_classes.ndim > 1:
                    all_classes = all_classes.flatten()

                # Apply Soft-NMS
                iou_thres = config.get('inference', {}).get('iou_thres', 0.25)
                all_boxes, all_confidences, keep_indices = soft_nms(
                    all_boxes, all_confidences,
                    iou_threshold=iou_thres,
                    sigma=0.5,
                    score_threshold=config.get('inference', {}).get('conf_thres', 0.15)
                )
                
                keep_indices = np.array(keep_indices) if len(keep_indices) > 0 else np.array([])

                # Filter detections
                if len(keep_indices) > 0:
                    all_boxes = all_boxes[keep_indices]
                    all_confidences = all_confidences[keep_indices]
                    all_classes = all_classes[keep_indices]

                    if all_masks is not None:
                        all_masks = all_masks[keep_indices]
                        
            except Exception as e:
                print(f"Warning: Soft-NMS failed: {e}, falling back to Hard NMS")
                use_soft_nms = False
        
        if not use_soft_nms:
            # Fallback to torchvision Hard NMS
            try:
                from torchvision.ops import nms as torchvision_nms

                # Ensure proper shapes
                if all_boxes.shape[1] != 4:
                    print(f"Warning: Unexpected all_boxes shape {all_boxes.shape}, expected (N, 4)")
                    return boxes, classes, confidences, masks

                if all_confidences.ndim == 0:
                    all_confidences = np.array([all_confidences])
                if all_classes.ndim == 0:
                    all_classes = np.array([all_classes])

                # Flatten if needed
                if all_confidences.ndim > 1:
                    all_confidences = all_confidences.flatten()
                if all_classes.ndim > 1:
                    all_classes = all_classes.flatten()

                # Convert to tensors for NMS
                boxes_tensor = torch.from_numpy(all_boxes.astype(np.float32))
                scores_tensor = torch.from_numpy(all_confidences.astype(np.float32))

                # Apply torchvision NMS
                iou_thres = config.get('inference', {}).get('iou_thres', 0.25)
                keep_indices = torchvision_nms(boxes_tensor, scores_tensor, iou_thres)
                keep_indices = keep_indices.numpy()

                # Filter detections
                if len(keep_indices) > 0:
                    all_boxes = all_boxes[keep_indices]
                    all_confidences = all_confidences[keep_indices]
                    all_classes = all_classes[keep_indices]

                    if all_masks is not None:
                        all_masks = all_masks[keep_indices]

            except ImportError:
                print("Warning: torchvision not available, skipping NMS")
            except Exception as e:
                print(f"Warning: NMS failed: {e}")
    
    return all_boxes, all_classes, all_confidences, all_masks


def watershed_separation(
    image: np.ndarray,
    masks: np.ndarray,
    boxes: np.ndarray,
    config: dict,
) -> np.ndarray:
    """
    Use watershed algorithm to separate clumped cells.
    
    Args:
        image: Input image
        masks: Current masks
        boxes: Current bounding boxes
        config: Configuration dictionary
    
    Returns:
        Updated masks with better separation
    """
    watershed_config = config.get('inference', {}).get('watershed', {})
    
    if not watershed_config.get('enabled', False):
        return masks
    
    if masks is None or len(masks) == 0:
        return masks
    
    # For each detection, check if it might contain multiple cells
    updated_masks = []
    
    for i in range(len(masks)):
        mask = masks[i]
        
        if i < len(boxes):
            x1, y1, x2, y2 = boxes[i].astype(int)
            bbox_mask = mask[y1:y2, x1:x2].copy()
            
            if bbox_mask.size == 0:
                updated_masks.append(mask)
                continue
            
            # Check if mask has multiple local maxima (potential clumping)
            from scipy import ndimage
            
            # Calculate distance transform
            binary = (bbox_mask > 0.5).astype(np.uint8)
            if np.sum(binary) < 10:
                updated_masks.append(mask)
                continue
            
            try:
                distance = ndimage.distance_transform_edt(binary)
                
                # Find local maxima
                local_max = ndimage.maximum_filter(distance, size=10)
                peaks = (distance == local_max) & (distance > 2)
                
                num_peaks = np.sum(peaks)
                
                if num_peaks > 1 and num_peaks <= 4:  # Likely clumped cells
                    # Use watershed to separate
                    markers = ndimage.label(peaks)[0]
                    labels = ndimage.watershed_ift(
                        (binary * 255).astype(np.uint8), 
                        markers
                    )
                    
                    # Create separate masks for each cell
                    for label in range(1, num_peaks + 1):
                        cell_mask = (labels == label).astype(np.uint8)
                        
                        # Put back in original position
                        full_mask = np.zeros_like(mask)
                        full_mask[y1:y2, x1:x2] = cell_mask
                        updated_masks.append(full_mask)
                else:
                    updated_masks.append(mask)
            except Exception as e:
                # If watershed fails, keep original mask
                updated_masks.append(mask)
        else:
            updated_masks.append(mask)
    
    return np.array(updated_masks) if updated_masks else masks


def apply_mask_refinement(
    masks: np.ndarray,
    boxes: np.ndarray,
    confidences: np.ndarray,
    config: dict,
    orig_h: int,
    orig_w: int,
) -> np.ndarray:
    """
    Apply mask refinement including morphological cleanup and area Args:
        masks filtering.
    
   : Detection masks
        boxes: Bounding boxes
        confidences: Confidence scores
        config: Configuration dictionary
        orig_h: Original image height
        orig_w: Original image width
    
    Returns:
        Refined masks
    """
    if masks is None or len(masks) == 0:
        return masks
    
    mask_config = config.get('inference', {}).get('mask_refinement', {})
    
    if not mask_config.get('enabled', False):
        return masks
    
    min_area = mask_config.get('min_mask_area', 50)
    apply_morphological = mask_config.get('morphological', True)
    
    refined_masks = []
    
    for i in range(len(masks)):
        mask = masks[i].copy()
        
        # Ensure mask is binary
        binary = (mask > 0.5).astype(np.uint8)
        
        if apply_morphological:
            # Morphological operations to clean up
            kernel = np.ones((3, 3), np.uint8)
            
            # Fill small holes
            binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
            
            # Remove small noise
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        
        # Filter by minimum area
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, 8)
        
        filtered = np.zeros_like(binary)
        
        for label in range(1, num_labels):
            area = stats[label, cv2.CC_STAT_AREA]
            if area >= min_area:
                filtered[labels == label] = 1
        
        refined_masks.append(filtered)
    
    return np.array(refined_masks)


def draw_annotations(
    image: np.ndarray,
    boxes: np.ndarray,
    masks: np.ndarray = None,
    classes: np.ndarray = None,
    confidences: np.ndarray = None,
    class_names: dict = None,
    colors: dict = None,
    conf_thres: float = 0.25,
) -> np.ndarray:
    """
    Draw bounding boxes, masks, and labels on image.
    
    Args:
        image: Input image (BGR format)
        boxes: Bounding boxes [x1, y1, x2, y2]
        masks: Segmentation masks (each mask is for a specific cell)
        classes: Class indices
        confidences: Confidence scores (rounded to 2 decimals)
        class_names: Mapping from class index to name
        colors: BGR colors for each class
        conf_thres: Confidence threshold
    
    Returns:
        Annotated image
    """
    annotated = image.copy()
    h, w = annotated.shape[:2]
    
    if boxes is None or len(boxes) == 0:
        return annotated
    
    num_detections = len(boxes)
    
    for i in range(num_detections):
        # Get individual detection data
        box = boxes[i]
        cls = classes[i] if classes is not None else 0
        conf = confidences[i] if confidences is not None else 1.0
        
        if conf < conf_thres:
            continue
        
        # Get color and class name
        color = colors.get(int(cls), (0, 255, 0)) if colors else (0, 255, 0)
        class_name = class_names.get(int(cls), f"Class {cls}") if class_names else f"Class {cls}"
        
        # Bounding box coordinates
        x1, y1, x2, y2 = box.astype(int)
        
        # Draw bounding box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        
        # Draw label background
        label = f"{class_name}: {conf:.2f}"  # 2 decimal places
        (text_width, text_height), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
        )
        
        # Label background
        cv2.rectangle(
            annotated,
            (x1, y1 - text_height - 10),
            (x1 + text_width + 10, y1),
            color,
            -1
        )
        
        # Label text
        cv2.putText(
            annotated,
            label,
            (x1 + 5, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2
        )
        
        # Draw segmentation mask for THIS specific cell
        if masks is not None and i < len(masks):
            mask = masks[i]
            if isinstance(mask, np.ndarray):
                # Check if mask is full image size
                if mask.shape == (h, w):
                    # Full image mask - crop to bounding box region
                    mask_cropped = mask[y1:y2, x1:x2]
                else:
                    # Resized/cropped mask - use as is or resize
                    mask_cropped = cv2.resize(
                        mask.astype(np.float32), 
                        (x2 - x1, y2 - y1),
                        interpolation=cv2.INTER_NEAREST
                    )
                
                # Create mask for this cell in the correct position
                cell_mask = np.zeros((h, w), dtype=np.uint8)
                cell_mask[y1:y2, x1:x2] = (mask_cropped > 0.5).astype(np.uint8)
                
                # Create colored mask overlay
                colored_mask = np.zeros_like(annotated)
                colored_mask[:] = color
                
                # Apply mask with transparency
                overlay = annotated.copy()
                alpha = 0.3
                
                # Apply colored mask where cell_mask is active
                for c in range(3):
                    overlay[cell_mask == 1, c] = (
                        alpha * colored_mask[cell_mask == 1, c] +
                        (1 - alpha) * overlay[cell_mask == 1, c]
                    )
                
                annotated = cv2.addWeighted(overlay, 1, annotated, 0, 0)
                
                # Draw mask contour
                contours, _ = cv2.findContours(
                    cell_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                cv2.drawContours(annotated, contours, -1, color, 1)
        
        # Draw center point
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        cv2.circle(annotated, (cx, cy), 4, color, -1)
    
    return annotated


def predict_single_image(
    model: YOLO,
    image_path: str,
    config: dict,
    save_output: bool = True,
    output_dir: str = "output/predictions",
) -> dict:
    """
    Predict on a single image with MAXIMUM CELL COVERAGE.
    
    Uses multi-scale inference, secondary detection passes, and advanced
    post-processing to ensure ALL cells are detected with high confidence.
    
    Returns:
        Dictionary with predictions and optionally saved path
    """
    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not read image {image_path}")
        return None
    
    # Get original dimensions
    orig_h, orig_w = image.shape[:2]
    
    inference_config = config['inference']
    
    # =========================================================================
    # STEP 1: Multi-scale inference
    # =========================================================================
    multi_scale_results = multi_scale_inference(model, image, config)
    
    # Merge results from all scales
    boxes, classes, confidences, masks = merge_multi_scale_results(
        multi_scale_results, orig_h, orig_w, config
    )
    
    print(f"After multi-scale: {len(boxes)} detections")
    
    # =========================================================================
    # STEP 2: Secondary detection pass for missed cells
    # =========================================================================
    boxes, classes, confidences, masks = secondary_detection_pass(
        model, image, boxes, masks, confidences, classes, config, orig_h, orig_w
    )
    
    print(f"After secondary pass: {len(boxes)} detections")
    
    # =========================================================================
    # STEP 3: Clip masks to bounding boxes (prevent overflow)
    # =========================================================================
    if masks is not None and len(masks) > 0:
        masks = clip_masks_to_bboxes(masks, boxes, orig_h, orig_w)
    
    # =========================================================================
    # STEP 4: Apply mask refinement (morphological cleanup)
    # =========================================================================
    if masks is not None and len(masks) > 0:
        masks = apply_mask_refinement(masks, boxes, confidences, config, orig_h, orig_w)
    
    # =========================================================================
    # STEP 5: Skip watershed separation (disabled - not needed for RBC cells)
    # =========================================================================

    # =========================================================================
    # STEP 6: Resolve overlapping masks
    # =========================================================================
    if masks is not None and len(masks) > 0:
        masks, _ = resolve_overlapping_masks(masks, boxes, confidences)
    
    # =========================================================================
    # STEP 7: Boost confidence based on mask quality
    # =========================================================================
    if masks is not None and len(masks) > 0:
        confidences = boost_confidence(confidences, masks, boxes, config)
    
    # =========================================================================
    # STEP 8: Final NMS to clean up - use Soft-NMS for overlapping RBCs
    # =========================================================================
    if len(boxes) > 0 and len(boxes.shape) == 2 and boxes.shape[0] > 0:
        use_soft_nms = inference_config.get('soft_nms', True)
        
        if use_soft_nms:
            try:
                # Ensure proper shapes
                if boxes.shape[1] != 4:
                    print(f"Warning: Unexpected boxes shape {boxes.shape}, expected (N, 4)")
                else:
                    if confidences.ndim == 0:
                        confidences = np.array([confidences])
                    if classes.ndim == 0:
                        classes = np.array([classes])

                    # Flatten if needed
                    if confidences.ndim > 1:
                        confidences = confidences.flatten()
                    if classes.ndim > 1:
                        classes = classes.flatten()

                    # Apply Soft-NMS
                    iou_thres = inference_config.get('iou_thres', 0.25)
                    boxes, confidences, keep_indices = soft_nms(
                        boxes, confidences,
                        iou_threshold=iou_thres,
                        sigma=0.5,
                        score_threshold=inference_config.get('conf_thres', 0.15)
                    )
                    
                    keep_indices = np.array(keep_indices) if len(keep_indices) > 0 else np.array([])

                    # Filter detections
                    if len(keep_indices) > 0:
                        boxes = boxes[keep_indices]
                        classes = classes[keep_indices]
                        confidences = confidences[keep_indices]

                        if masks is not None:
                            masks = masks[keep_indices]
                            
            except Exception as e:
                print(f"Warning: Soft-NMS failed: {e}, falling back to Hard NMS")
                use_soft_nms = False
        
        if not use_soft_nms:
            # Fallback to torchvision Hard NMS
            try:
                from torchvision.ops import nms as torchvision_nms

                # Ensure proper shapes
                if boxes.shape[1] != 4:
                    print(f"Warning: Unexpected boxes shape {boxes.shape}, expected (N, 4)")
                else:
                    if confidences.ndim == 0:
                        confidences = np.array([confidences])
                    if classes.ndim == 0:
                        classes = np.array([classes])

                    # Flatten if needed
                    if confidences.ndim > 1:
                        confidences = confidences.flatten()
                    if classes.ndim > 1:
                        classes = classes.flatten()

                    # Convert to tensors for NMS
                    boxes_tensor = torch.from_numpy(boxes.astype(np.float32))
                    scores_tensor = torch.from_numpy(confidences.astype(np.float32))

                    # Apply torchvision NMS
                    iou_thres = inference_config.get('iou_thres', 0.25)
                    keep_indices = torchvision_nms(boxes_tensor, scores_tensor, iou_thres)
                    keep_indices = keep_indices.numpy()

                    # Filter detections
                    if len(keep_indices) > 0:
                        boxes = boxes[keep_indices]
                        classes = classes[keep_indices]
                        confidences = confidences[keep_indices]

                        if masks is not None:
                            masks = masks[keep_indices]

            except ImportError:
                print("Warning: torchvision not available, skipping NMS")
            except Exception as e:
                print(f"Warning: NMS failed: {e}")
    
    print(f"Final detections: {len(boxes)}")
    
    # =========================================================================
    # STEP 9: Draw annotations
    # =========================================================================
    class_names = get_class_names(config)
    colors = get_class_colors(config)
    
    # Apply minimum confidence threshold for display
    min_conf_thres = inference_config.get('conf_thres', 0.15)
    
    annotated = draw_annotations(
        image.copy(),
        boxes,
        masks,
        classes,
        confidences,
        class_names,
        colors,
        conf_thres=min_conf_thres,
    )
    
    # =========================================================================
    # STEP 10: Prepare results
    # =========================================================================
    prediction_result = {
        'image_path': image_path,
        'image_name': os.path.basename(image_path),
        'total_cells': len(boxes),
        'boxes': boxes.tolist(),
        'classes': classes.tolist(),
        'confidences': confidences.tolist(),
    }
    
    # Count cells per class
    class_counts = defaultdict(int)
    for cls in classes:
        class_counts[int(cls)] += 1
    
    prediction_result['class_counts'] = dict(class_counts)
    
    # Save annotated image
    if save_output:
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, os.path.basename(image_path))
        cv2.imwrite(save_path, annotated)
        prediction_result['annotated_path'] = save_path
        print(f"Saved: {save_path}")
    
    return prediction_result


def predict_folder(
    model: YOLO,
    folder_path: str,
    config: dict,
    output_dir: str = "output/predictions",
    save_images: bool = True,
) -> pd.DataFrame:
    """
    Predict on all images in a folder.
    
    Returns:
        DataFrame with all predictions
    """
    # Get all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']
    image_files = [
        f for f in os.listdir(folder_path)
        if os.path.splitext(f)[1].lower() in image_extensions
    ]
    
    print(f"Found {len(image_files)} images in {folder_path}")
    
    all_predictions = []
    
    for image_file in tqdm(image_files, desc="Processing images"):
        image_path = os.path.join(folder_path, image_file)
        
        result = predict_single_image(
            model,
            image_path,
            config,
            save_output=save_images,
            output_dir=output_dir,
        )
        
        if result:
            all_predictions.append(result)
    
    # Create summary DataFrame
    df = pd.DataFrame(all_predictions)
    
    # Save results
    results_csv_path = os.path.join(output_dir, "predictions_summary.csv")
    df.to_csv(results_csv_path, index=False)
    print(f"Results saved to: {results_csv_path}")
    
    # Print summary
    print("\n" + "="*60)
    print("Prediction Summary")
    print("="*60)
    print(f"Total images processed: {len(all_predictions)}")
    print(f"Total cells detected: {df['total_cells'].sum()}")
    
    # Overall class distribution
    all_classes = []
    for _, row in df.iterrows():
        all_classes.extend(row['classes'])
    
    if all_classes:
        from collections import Counter
        class_counts = Counter(all_classes)
        class_names = get_class_names(config)
        print("\nCells per class:")
        for cls_id, count in sorted(class_counts.items()):
            name = class_names.get(cls_id, f"Class {cls_id}")
            print(f"  {name}: {count}")
    
    # Confidence statistics
    all_confidences = []
    for _, row in df.iterrows():
        all_confidences.extend(row['confidences'])
    
    if all_confidences:
        print(f"\nConfidence Statistics:")
        print(f"  Mean: {np.mean(all_confidences):.3f}")
        print(f"  Std: {np.std(all_confidences):.3f}")
        print(f"  Min: {np.min(all_confidences):.3f}")
        print(f"  Max: {np.max(all_confidences):.3f}")
    
    print("="*60)
    
    return df


def create_visualization(
    df: pd.DataFrame,
    output_dir: str = "output/predictions",
    sample_size: int = 9,
) -> None:
    """Create a grid visualization of sample predictions."""
    if len(df) == 0:
        return
    
    sample_df = df.sample(min(sample_size, len(df)))
    
    fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    axes = axes.flatten()
    
    for idx, (_, row) in enumerate(sample_df.iterrows()):
        if idx >= 9:
            break
        
        # Load and display image
        if 'annotated_path' in row and os.path.exists(row['annotated_path']):
            img = cv2.imread(row['annotated_path'])
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            axes[idx].imshow(img)
        
        axes[idx].set_title(
            f"{row['image_name']}\nCells: {row['total_cells']}",
            fontsize=10
        )
        axes[idx].axis('off')
    
    plt.suptitle("RBC Cell Detection Samples", fontsize=16)
    plt.tight_layout()
    
    grid_path = os.path.join(output_dir, "prediction_grid.png")
    plt.savefig(grid_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Visualization saved to: {grid_path}")


def validate_input_path(input_path: str) -> tuple:
    """
    Validate input path and return (is_valid, is_file, is_folder, message).
    """
    if not input_path:
        return False, False, False, "Input path is empty"
    
    # Check if path exists
    if not os.path.exists(input_path):
        # Try to find similar paths
        suggestions = []
        base_paths = [
            "dataset/images/val",
            "dataset/images/train", 
            "dataset/images/test_unlabeled",
            "dataset/images",
        ]
        
        for base in base_paths:
            if os.path.exists(base):
                basename = os.path.basename(input_path)
                if basename:
                    full_path = os.path.join(base, basename)
                    if os.path.exists(full_path):
                        suggestions.append(full_path)
        
        msg = f"Error: Input path does not exist: {input_path}\n"
        if suggestions:
            msg += f"\nDid you mean one of these?\n"
            for s in suggestions[:5]:
                msg += f"  - {s}\n"
        else:
            msg += f"\nAvailable folders:\n"
            for base in base_paths:
                if os.path.exists(base):
                    count = len([f for f in os.listdir(base) if f.endswith(('.jpg', '.png'))])
                    msg += f"  - {base} ({count} images)\n"
        return False, False, False, msg
    
    # Check if it's a file or folder
    is_file = os.path.isfile(input_path)
    is_folder = os.path.isdir(input_path)
    
    if is_file:
        ext = os.path.splitext(input_path)[1].lower()
        if ext not in ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']:
            return False, False, False, f"Error: Unsupported file format: {ext}"
        return True, True, False, f"Valid file: {input_path}"
    
    if is_folder:
        image_files = [
            f for f in os.listdir(input_path)
            if os.path.splitext(f)[1].lower() in ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']
        ]
        if len(image_files) == 0:
            return False, False, False, f"Error: No images found in folder: {input_path}"
        return True, False, True, f"Valid folder: {input_path} ({len(image_files)} images)"
    
    return False, False, False, "Error: Path is neither a file nor folder"


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="RBC Cell Segmentation - Prediction",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process entire validation folder (default)
  python predict_rbc.py --input dataset/images/val --output output/predictions
  
  # Process single image
  python predict_rbc.py --input dataset/images/val/4.jpg --output output/predictions
  
  # Process test folder
  python predict_rbc.py --input dataset/images/test_unlabeled --output output/predictions/test
  
  # Process train folder
  python predict_rbc.py --input dataset/images/train --output output/predictions/train
        """
    )
    
    parser.add_argument(
        '--input', '-i',
        type=str,
        default="dataset/images/val",
        help='Input image or folder path (default: dataset/images/val)'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        default="output/predictions",
        help='Output directory for predictions (default: output/predictions)'
    )
    parser.add_argument(
        '--model', '-m',
        type=str,
        default=None,
        help='Path to model weights (default: best.pt in runs/segment)'
    )
    parser.add_argument(
        '--config', '-c',
        type=str,
        default="config.yaml",
        help='Path to config file'
    )
    parser.add_argument(
        '--save-images',
        action='store_true',
        default=True,
        help='Save annotated images'
    )
    parser.add_argument(
        '--conf-thres',
        type=float,
        default=None,
        help='Confidence threshold (default: from config)'
    )
    parser.add_argument(
        '--no-save-images',
        action='store_true',
        help='Do not save annotated images'
    )
    
    return parser.parse_args()


def main():
    """Main prediction pipeline."""
    args = parse_arguments()
    
    # Load config
    config = load_config(args.config)
    
    # Override confidence threshold if provided
    if args.conf_thres is not None:
        config['inference']['conf_thres'] = args.conf_thres
    
    # Validate input path
    is_valid, is_file, is_folder, message = validate_input_path(args.input)
    
    if not is_valid:
        print(message)
        return
    
    print(message)
    
    # Load model
    model = load_model(args.model, config)
    
    # Check if input is file or folder
    if is_file:
        # Single image
        result = predict_single_image(
            model,
            args.input,
            config,
            save_output=not args.no_save_images,
            output_dir=args.output,
        )
        
        if result:
            print("\n" + "="*60)
            print("Prediction Result")
            print("="*60)
            print(f"Image: {result['image_name']}")
            print(f"Total cells detected: {result['total_cells']}")
            print(f"Class distribution:")
            class_names = get_class_names(config)
            for cls_id, count in result['class_counts'].items():
                name = class_names.get(cls_id, f"Class {cls_id}")
                print(f"  {name}: {count}")
            
            if 'annotated_path' in result:
                print(f"Annotated image saved: {result['annotated_path']}")
    
    elif is_folder:
        # Folder
        df = predict_folder(
            model,
            args.input,
            config,
            output_dir=args.output,
            save_images=not args.no_save_images,
        )
        
        # Create visualization
        create_visualization(df, args.output)
    
    else:
        print(f"Error: Invalid input path: {args.input}")


if __name__ == "__main__":
    main()