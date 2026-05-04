# pipeline/inference.py
from ultralytics import YOLO
import torch
import cv2
from cnn.model import RBCClassifier
from cnn.utils import extract_morph_features

def crop_with_padding(image, box, pad=0.15):
    x1, y1, x2, y2 = map(int, box)
    h, w = image.shape[:2]

    dx = int((x2 - x1) * pad)
    dy = int((y2 - y1) * pad)

    x1, y1 = max(0, x1 - dx), max(0, y1 - dy)
    x2, y2 = min(w, x2 + dx), min(h, y2 + dy)

    return image[y1:y2, x1:x2]


def run_pipeline(image_path):
    yolo = YOLO("yolo/best.pt")
    cnn = RBCClassifier(num_classes=12).cuda()
    cnn.load_state_dict(torch.load("cnn/cnn_model.pt"))
    cnn.eval()

    image = cv2.imread(image_path)

    results = yolo(image)

    outputs = []

    for r in results:
        boxes = r.boxes.xyxy.cpu().numpy()
        masks = r.masks.data.cpu().numpy()

        for i in range(len(boxes)):
            crop = crop_with_padding(image, boxes[i])

            crop = preprocess(crop).unsqueeze(0).cuda()

            morph = extract_morph_features(masks[i])
            morph = torch.tensor(morph).unsqueeze(0).cuda()

            cnn_out = torch.softmax(cnn(crop, morph), dim=1)

            outputs.append((boxes[i], cnn_out))

    return outputs