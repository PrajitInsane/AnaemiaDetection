import os
import shutil
from sklearn.model_selection import train_test_split

IMG_SRC = "Chula-RBC-12-Dataset-main/Dataset"
LBL_SRC = "Chula-RBC-12-Dataset-main/YOLO_LABELS"

OUT_IMG = "dataset/images"
OUT_LBL = "dataset/labels"

os.makedirs(OUT_IMG, exist_ok=True)
os.makedirs(OUT_LBL, exist_ok=True)

# Create output folders
for split in ["train", "val", "test_unlabeled"]:
    os.makedirs(os.path.join(OUT_IMG, split), exist_ok=True)
    if split != "test_unlabeled":
        os.makedirs(os.path.join(OUT_LBL, split), exist_ok=True)

paired_images = []
unlabeled_images = []

# 🔹 Step 1: Separate labeled vs unlabeled
for img in os.listdir(IMG_SRC):
    if not img.lower().endswith(".jpg"):
        continue

    label = img.replace(".jpg", ".txt")
    label_path = os.path.join(LBL_SRC, label)

    if os.path.exists(label_path) and os.path.getsize(label_path) > 0:
        paired_images.append(img)
    else:
        unlabeled_images.append(img)

# 🔹 Step 2: Train/Val split (ONLY labeled images)
train_imgs, val_imgs = train_test_split(
    paired_images, test_size=0.2, random_state=42
)

# 🔹 Step 3: Copy files
def copy_pair(img_name, split):
    shutil.copy(
        os.path.join(IMG_SRC, img_name),
        os.path.join(OUT_IMG, split, img_name)
    )
    shutil.copy(
        os.path.join(LBL_SRC, img_name.replace(".jpg", ".txt")),
        os.path.join(OUT_LBL, split, img_name.replace(".jpg", ".txt"))
    )

for img in train_imgs:
    copy_pair(img, "train")

for img in val_imgs:
    copy_pair(img, "val")

# 🔹 Step 4: Copy unlabeled images
for img in unlabeled_images:
    shutil.copy(
        os.path.join(IMG_SRC, img),
        os.path.join(OUT_IMG, "test_unlabeled", img)
    )

print(f"Train images: {len(train_imgs)}")
print(f"Val images: {len(val_imgs)}")
print(f"Unlabeled images (test): {len(unlabeled_images)}")

