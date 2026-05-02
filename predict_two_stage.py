#!/usr/bin/env python3
"""
Two-Stage Inference: YOLO Detection + ResNet Classification
Combines detection confidence with classification confidence
"""

import os
import cv2
import torch
import numpy as np
import argparse
from pathlib import Path
from ultralytics import YOLO
from torchvision import transforms, models
import json
from tqdm import tqdm
from PIL import Image

class TwoStagePredictor:
    def __init__(self, yolo_model_path, resnet_model_path=None, device="cuda"):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        
        # Load YOLO
        print(f"Loading YOLO from {yolo_model_path}...")
        self.yolo_model = YOLO(yolo_model_path)
        
        # Load ResNet classifier if provided
        self.resnet_model = None
        self.class_names = {
            0: "Normal cell", 1: "Macrocyte", 2: "Microcyte", 3: "Spherocyte",
            4: "Target cell", 5: "Stomatocyte", 6: "Ovalocyte", 7: "Teardrop",
            8: "Burr cell", 9: "Schistocyte", 10: "Uncategorised",
            11: "Hypochromia", 12: "Elliptocyte"
        }
        
        if resnet_model_path:
            print(f"Loading ResNet from {resnet_model_path}...")
            
            # Load metadata first to get correct num_classes
            metadata_path = Path(resnet_model_path).parent / "metadata.json"
            num_classes = 13  # default
            class_names = None
            if metadata_path.exists():
                with open(metadata_path) as f:
                    metadata = json.load(f)
                    num_classes = metadata.get('num_classes', 13)
                    class_names = metadata.get('classes', None)
                    print(f"ResNet accuracy: {metadata.get('best_accuracy', 'N/A'):.2f}%")
            
            self.resnet_model = models.efficientnet_b3(pretrained=False)
            self.resnet_model.classifier[-1] = torch.nn.Linear(1536, num_classes)
            self.resnet_model.load_state_dict(torch.load(resnet_model_path, map_location=self.device))
            self.resnet_model = self.resnet_model.to(self.device)
            self.resnet_model.eval()
            
            # Update class names if loaded from metadata
            if class_names:
                self.class_names = {i: name for i, name in enumerate(class_names)}
        
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    
    def classify_crop(self, image, bbox):
        """Use ResNet to classify a cropped cell"""
        if self.resnet_model is None:
            return None, 0.0
        
        # Crop cell
        x1, y1, x2, y2 = bbox.astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2 = min(image.shape[1], x2)
        y2 = min(image.shape[0], y2)
        
        crop = image[y1:y2, x1:x2]
        
        if crop.size == 0:
            return None, 0.0
        
        # Convert BGR to RGB and predict
        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        crop_pil = Image.fromarray(crop_rgb)
        
        with torch.no_grad():
            input_tensor = self.transform(crop_pil).unsqueeze(0).to(self.device)
            outputs = self.resnet_model(input_tensor)
            probs = torch.softmax(outputs, dim=1)
            resnet_conf, resnet_class = probs.max(1)
        
        return int(resnet_class.item()), float(resnet_conf.item())
    
    def fuse_confidences(self, yolo_conf, yolo_class, resnet_conf, resnet_class, 
                        alpha=0.6, use_resnet_class=False):
        """
        Fuse YOLO and ResNet confidences
        alpha: weight for YOLO (0.6 means 60% YOLO + 40% ResNet)
        """
        if resnet_conf is None:
            # ResNet not available, use YOLO
            return yolo_conf, yolo_class
        
        # Always fuse confidences, even if ResNet is low
        # This helps reduce false positives
        fused_conf = alpha * yolo_conf + (1 - alpha) * resnet_conf
        
        # Use ResNet class if it has higher confidence
        final_class = resnet_class if resnet_conf > yolo_conf and use_resnet_class else yolo_class
        
        return fused_conf, final_class
    
    def predict(self, image_path, conf_threshold=0.65):
        """Predict on single image using two-stage approach"""
        
        image = cv2.imread(str(image_path))
        if image is None:
            return None
        
        # Stage 1: YOLO detection
        results = self.yolo_model(image, conf=conf_threshold, verbose=False)
        
        if not results or len(results) == 0 or results[0].boxes is None:
            return {
                'image': str(image_path),
                'detections': []
            }
        
        result = results[0]
        detections = []
        
        # Process each detection
        for i in range(len(result.boxes)):
            bbox = result.boxes.xyxy[i].cpu().numpy()
            conf = float(result.boxes.conf[i].cpu().numpy())
            class_id = int(result.boxes.cls[i].cpu().numpy())
            
            # Stage 2: ResNet classification (optional)
            resnet_class, resnet_conf = self.classify_crop(image, bbox)
            
            # Fuse confidences
            if self.resnet_model:
                final_conf, final_class = self.fuse_confidences(
                    conf, class_id, resnet_conf, resnet_class,
                    alpha=0.6,
                    use_resnet_class=True
                )
            else:
                final_conf, final_class = conf, class_id
            
            # Store detection
            detections.append({
                'class_id': int(final_class),
                'class_name': self.class_names.get(int(final_class), 'Unknown'),
                'bbox': bbox.tolist(),
                'yolo_conf': float(conf),
                'resnet_conf': float(resnet_conf) if resnet_conf else None,
                'final_conf': float(final_conf),
                'mask': result.masks[i].xy[0].tolist() if result.masks else None,
            })
        
        return {
            'image': str(image_path),
            'total_detections': len(detections),
            'mean_confidence': np.mean([d['final_conf'] for d in detections]) if detections else 0,
            'detections': detections
        }

def main():
    parser = argparse.ArgumentParser(description="Two-Stage RBC Detection & Classification")
    parser.add_argument('--input', '-i', type=str, required=True,
                       help='Input image or folder')
    parser.add_argument('--yolo-model', '-y', type=str, required=True,
                       help='YOLO model path')
    parser.add_argument('--resnet-model', '-r', type=str, default=None,
                       help='ResNet classifier model path (optional)')
    parser.add_argument('--output', '-o', type=str, default='output/predictions_two_stage',
                       help='Output directory')
    parser.add_argument('--conf-threshold', type=float, default=0.65,
                       help='Detection confidence threshold')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device (cuda or cpu)')
    
    args = parser.parse_args()
    
    # Create predictor
    predictor = TwoStagePredictor(args.yolo_model, args.resnet_model, args.device)
    
    # Create output directory
    os.makedirs(args.output, exist_ok=True)
    
    # Get input images
    input_path = Path(args.input)
    if input_path.is_file():
        image_paths = [input_path]
    else:
        image_paths = list(input_path.glob('*.jpg')) + list(input_path.glob('*.png'))
    
    print(f"\nProcessing {len(image_paths)} images...")
    
    all_results = []
    all_confidences = []
    
    for image_path in tqdm(image_paths):
        result = predictor.predict(str(image_path), args.conf_threshold)
        if result:
            all_results.append(result)
            if result['detections']:
                all_confidences.extend([d['final_conf'] for d in result['detections']])
    
    # Print summary
    total_detections = sum(r['total_detections'] for r in all_results)
    mean_confidence = np.mean(all_confidences) if all_confidences else 0
    median_confidence = np.median(all_confidences) if all_confidences else 0
    
    print(f"\n{'='*70}")
    print("📊 TWO-STAGE PREDICTION SUMMARY")
    print(f"{'='*70}")
    print(f"Images processed: {len(all_results)}")
    print(f"Total detections: {total_detections}")
    print(f"Mean confidence: {mean_confidence:.4f} ⭐")
    print(f"Median confidence: {median_confidence:.4f}")
    print(f"Min confidence: {min(all_confidences):.4f}")
    print(f"Max confidence: {max(all_confidences):.4f}")
    
    if args.resnet_model:
        print(f"\n✅ Two-stage approach:")
        print(f"   YOLO detection: ✓")
        print(f"   ResNet classification: ✓")
        print(f"   Confidence fusion: ✓")
    else:
        print(f"\n⚠️  Only YOLO detection running (ResNet not provided)")
    
    print(f"{'='*70}\n")
    
    # Save results
    output_file = os.path.join(args.output, 'predictions.json')
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"Results saved to: {output_file}")

if __name__ == "__main__":
    main()
