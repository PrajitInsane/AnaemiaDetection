import os
import cv2
import glob
import random

# -------- PATHS --------
IMAGE_DIR = "/home/b220467cs/FinalYearProject/Chula-RBC-12-Dataset-main/Dataset"
LABEL_DIR = "/home/b220467cs/FinalYearProject/Chula-RBC-12-Dataset-main/Label"

OUTPUT_ROOT = "/home/b220467cs/FinalYearProject/RBC"

# -------- CLASS MAPPING --------
TARGET_CLASSES = {
    1: "Macrocyte",
    2: "Microcyte",
    12: "Elliptocyte"
}

# -------- SPLIT RATIO --------
TRAIN_RATIO = 0.7
VAL_RATIO = 0.2
TEST_RATIO = 0.1

# -------- CREATE FOLDERS --------
for split in ["train", "val", "test"]:
    for cls_name in TARGET_CLASSES.values():
        os.makedirs(os.path.join(OUTPUT_ROOT, split, cls_name), exist_ok=True)

# -------- GET IMAGES --------
image_paths = glob.glob(os.path.join(IMAGE_DIR, "*.jpg"))

# shuffle once (important)
random.seed(42)
random.shuffle(image_paths)

# -------- SPLIT --------
n = len(image_paths)
train_end = int(n * TRAIN_RATIO)
val_end = int(n * (TRAIN_RATIO + VAL_RATIO))

train_imgs = image_paths[:train_end]
val_imgs = image_paths[train_end:val_end]
test_imgs = image_paths[val_end:]

def get_split(img_path):
    if img_path in train_imgs:
        return "train"
    elif img_path in val_imgs:
        return "val"
    else:
        return "test"


# -------- UTIL FUNCTIONS --------
def yolo_to_xyxy(box, img_w, img_h):
    x, y, w, h = box
    x1 = int((x - w/2) * img_w)
    y1 = int((y - h/2) * img_h)
    x2 = int((x + w/2) * img_w)
    y2 = int((y + h/2) * img_h)
    return x1, y1, x2, y2


def crop_with_padding(img, x1, y1, x2, y2, pad=0.15):
    h, w = img.shape[:2]

    dx = int((x2 - x1) * pad)
    dy = int((y2 - y1) * pad)

    x1 = max(0, x1 - dx)
    y1 = max(0, y1 - dy)
    x2 = min(w, x2 + dx)
    y2 = min(h, y2 + dy)

    return img[y1:y2, x1:x2]


# -------- MAIN LOOP --------
count = 0

for img_path in image_paths:
    filename = os.path.basename(img_path)
    label_path = os.path.join(LABEL_DIR, filename.replace(".jpg", ".txt"))

    if not os.path.exists(label_path):
        continue

    split = get_split(img_path)

    img = cv2.imread(img_path)
    h, w = img.shape[:2]

    with open(label_path, "r") as f:
        lines = f.readlines()

    for i, line in enumerate(lines):
        parts = line.strip().split()

        if len(parts) != 3:
            continue

        x = int(float(parts[0]))
        y = int(float(parts[1]))
        cls_id = int(parts[2])

        if cls_id not in TARGET_CLASSES:
            continue

        # -------- CREATE FAKE BOUNDING BOX --------
        box_size = 25  # 🔥 tune this (important)

        x1 = max(0, x - box_size)
        y1 = max(0, y - box_size)
        x2 = min(w, x + box_size)
        y2 = min(h, y + box_size)

        crop = crop_with_padding(img, x1, y1, x2, y2)

        if crop.size == 0:
            continue

        save_name = f"{filename[:-4]}_{i}.jpg"

        save_path = os.path.join(
            OUTPUT_ROOT,
            split,
            TARGET_CLASSES[cls_id],
            save_name
        )

        cv2.imwrite(save_path, crop)
        count += 1
print(f"Done! Saved {count} cropped cells.")