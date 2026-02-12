import cv2
import os
import math

IMG_DIR = "Chula-RBC-12-Dataset-main/Dataset"
RAW_LABELS = "Chula-RBC-12-Dataset-main/Label"
SEG_LABELS = "Chula-RBC-12-Dataset-main/YOLO_LABELS"

RADIUS = 30
NUM_POINTS = 16

os.makedirs(SEG_LABELS, exist_ok=True)

for img_file in os.listdir(IMG_DIR):

    if not img_file.endswith(".jpg"):
        continue

    txt_file = img_file.replace(".jpg", ".txt")
    txt_path = os.path.join(RAW_LABELS, txt_file)

    # ✅ Skip images without annotation
    if not os.path.exists(txt_path):
        continue

    img = cv2.imread(os.path.join(IMG_DIR, img_file))
    h, w, _ = img.shape

    seg_lines = []

    with open(txt_path) as f:
        for line in f:
            x, y, cls = map(float, line.strip().split())

            polygon = []

            for i in range(NUM_POINTS):
                angle = 2 * math.pi * i / NUM_POINTS
                px = x + RADIUS * math.cos(angle)
                py = y + RADIUS * math.sin(angle)

                # Clip to image
                px = min(max(px, 0), w - 1)
                py = min(max(py, 0), h - 1)

                # Normalize
                polygon.append(px / w)
                polygon.append(py / h)

            seg_lines.append(
                str(int(cls)) + " " + " ".join(map(str, polygon))
            )

    if seg_lines:
        with open(os.path.join(SEG_LABELS, txt_file), "w") as f:
            f.write("\n".join(seg_lines))

