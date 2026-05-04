import torch
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns

from torchvision import transforms
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import classification_report, confusion_matrix

from model import RBCClassifier
from dataset import RBCDataset

# -------- CLASS MAP --------
CLASS_MAP = {
    "Normal cell": 0,
    "Macrocyte": 1,
    "Microcyte": 2,
    "Spherocyte": 3,
    "Target cell": 4,
    "Stomatocyte": 5,
    "Ovalocyte": 6,
    "Teardrop": 7,
    "Burr cell": 8,
    "Schistocyte": 9,
    "Hypochromia": 10,
    "Elliptocyte": 11
}

NUM_CLASSES = len(CLASS_MAP)

# -------- LOAD DATA --------
def load_paths_and_labels(root_dir):
    image_paths = []
    labels = []

    for class_name, class_id in CLASS_MAP.items():
        class_folder = os.path.join(root_dir, class_name)

        if not os.path.exists(class_folder):
            print(f"⚠️ Missing folder: {class_name}")
            continue

        for img_name in os.listdir(class_folder):
            if img_name.endswith(".jpg") or img_name.endswith(".png"):
                image_paths.append(os.path.join(class_folder, img_name))
                labels.append(class_id)

    return image_paths, labels


# -------- CLASS WEIGHTS --------
def compute_class_weights(labels):
    labels_np = np.array(labels)

    class_counts = np.bincount(labels_np, minlength=NUM_CLASSES)
    class_counts[class_counts == 0] = 1

    weights = class_counts.sum() / (NUM_CLASSES * class_counts)
    weights = weights / weights.mean()

    return torch.tensor(weights, dtype=torch.float)


# -------- SAMPLER --------
def get_sampler(labels):
    labels_np = np.array(labels)

    class_counts = np.bincount(labels_np, minlength=NUM_CLASSES)
    class_counts[class_counts == 0] = 1

    class_weights = 1.0 / class_counts
    sample_weights = class_weights[labels_np]

    return WeightedRandomSampler(sample_weights, len(sample_weights))


# -------- TRAIN --------
def train():

    train_dir = "/home/b220467cs/FinalYearProject/RBC/train"
    val_dir = "/home/b220467cs/FinalYearProject/RBC/val"

    train_paths, train_labels = load_paths_and_labels(train_dir)
    val_paths, val_labels = load_paths_and_labels(val_dir)

    print("Classes:", CLASS_MAP)
    print("Train samples:", len(train_paths))
    print("Val samples:", len(val_paths))

    # -------- TRANSFORMS --------
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    train_dataset = RBCDataset(train_paths, train_labels, transform)
    val_dataset = RBCDataset(val_paths, val_labels, transform)

    sampler = get_sampler(train_labels)

    train_loader = DataLoader(
        train_dataset,
        batch_size=16,
        sampler=sampler,
        num_workers=2,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=16,
        shuffle=False
    )

    class_weights = compute_class_weights(train_labels)
    print("Class weights:", class_weights)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    model = RBCClassifier(num_classes=NUM_CLASSES).to(device)

    criterion = torch.nn.CrossEntropyLoss(weight=class_weights.to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # -------- TRAIN SETTINGS --------
    EPOCHS = 30
    PATIENCE = 7

    best_acc = 0
    patience_counter = 0

    best_model_path = "best_cnn_model.pt"

    idx_to_class = {v: k for k, v in CLASS_MAP.items()}
    class_names = [idx_to_class[i] for i in range(NUM_CLASSES)]

    for epoch in range(EPOCHS):

        # ===== TRAIN =====
        model.train()
        train_loss = 0

        for imgs, morph, labels in train_loader:
            imgs = imgs.to(device)
            morph = morph.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(imgs, morph)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        # ===== VALIDATION =====
        model.eval()
        val_loss = 0

        all_preds = []
        all_labels = []

        with torch.no_grad():
            for imgs, morph, labels in val_loader:
                imgs = imgs.to(device)
                morph = morph.to(device)
                labels = labels.to(device)

                outputs = model(imgs, morph)
                loss = criterion(outputs, labels)

                val_loss += loss.item()

                preds = torch.argmax(outputs, dim=1)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        avg_val_loss = val_loss / len(val_loader)

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)

        accuracy = (all_preds == all_labels).mean() * 100

        print(f"\nEpoch [{epoch+1}/{EPOCHS}]")
        print(f"Train Loss: {avg_train_loss:.4f}")
        print(f"Val Loss: {avg_val_loss:.4f}")
        print(f"Val Accuracy: {accuracy:.2f}%")

        # ===== SAVE BEST =====
        if accuracy > best_acc:
            best_acc = accuracy
            patience_counter = 0

            torch.save(model.state_dict(), best_model_path)
            print(f"✅ Best model saved ({best_acc:.2f}%)")

            # ---- Save classification report ----
            report = classification_report(
                all_labels,
                all_preds,
                target_names=class_names,
                digits=4
            )

            with open("best_classification_report.txt", "w") as f:
                f.write(report)

            # ---- Save confusion matrix image ----
            cm = confusion_matrix(all_labels, all_preds)

            plt.figure(figsize=(10, 8))
            sns.heatmap(cm, annot=True, fmt='d',
                        xticklabels=class_names,
                        yticklabels=class_names)
            plt.xlabel("Predicted")
            plt.ylabel("Actual")
            plt.title("Confusion Matrix (Best Model)")
            plt.tight_layout()
            plt.savefig("best_confusion_matrix.png")
            plt.close()

        else:
            patience_counter += 1
            print(f"⏳ No improvement ({patience_counter}/{PATIENCE})")

        # ===== EARLY STOPPING =====
        if patience_counter >= PATIENCE:
            print("🛑 Early stopping triggered!")
            break

    print(f"\n🔥 FINAL BEST ACCURACY: {best_acc:.2f}%")
    print("Training complete.")


# -------- MAIN --------
if __name__ == "__main__":
    train()