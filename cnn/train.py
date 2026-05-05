import torch
import os
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

from dataset import RBCDataset, get_sampler, CLASS_MAP
from model import RBCEnsembleClassifier  # your ensemble model

# -------- WEIGHTED FOCAL LOSS --------
class WeightedFocalLoss(nn.Module):
    def __init__(self, class_weights, gamma=2, smoothing=0.1):
        super().__init__()
        self.gamma = gamma
        self.smoothing = smoothing
        self.register_buffer("class_weights", class_weights)

    def forward(self, logits, targets):
        num_classes = logits.size(1)
        with torch.no_grad():
            true_dist = torch.zeros_like(logits)
            true_dist.fill_(self.smoothing / (num_classes - 1))
            true_dist.scatter_(1, targets.unsqueeze(1), 1 - self.smoothing)

        log_probs = torch.log_softmax(logits, dim=1)
        probs = torch.exp(log_probs)
        sample_weights = self.class_weights[targets].unsqueeze(1)
        loss = -true_dist * ((1 - probs) ** self.gamma) * log_probs * sample_weights
        return loss.sum(dim=1).mean()

# -------- CONFUSION MATRIX --------
def save_cm(cm, names, path):
    cm = cm.astype(float)/cm.sum(axis=1, keepdims=True)
    plt.figure(figsize=(10,8))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues", xticklabels=names, yticklabels=names)
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.tight_layout(); plt.savefig(path); plt.close()

# -------- TRAINING FUNCTION --------
def train():
    train_dir = "/home/b220467cs/FinalYearProject/RBC/train"
    val_dir   = "/home/b220467cs/FinalYearProject/RBC/val"

    # Load image paths & labels
    train_paths = []
    train_labels = []
    val_paths = []
    val_labels = []

    for cname, cid in CLASS_MAP.items():
        tdir = f"{train_dir}/{cname}"
        vdir = f"{val_dir}/{cname}"

        if os.path.exists(tdir):
            for f in os.listdir(tdir):
                if f.endswith((".jpg",".png")):
                    train_paths.append(f"{tdir}/{f}")
                    train_labels.append(cid)

        if os.path.exists(vdir):
            for f in os.listdir(vdir):
                if f.endswith((".jpg",".png")):
                    val_paths.append(f"{vdir}/{f}")
                    val_labels.append(cid)

    print("Train:", len(train_paths), "Val:", len(val_paths))

    # Datasets
    train_dataset = RBCDataset(train_paths, train_labels)
    val_dataset   = RBCDataset(val_paths, val_labels)

    # DataLoaders
    sampler = get_sampler(train_labels)
    train_loader = DataLoader(train_dataset, batch_size=16, sampler=sampler)
    val_loader   = DataLoader(val_dataset, batch_size=16)

    # Device & model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RBCEnsembleClassifier(len(CLASS_MAP)).to(device)

    # Loss, optimizer, scheduler
    class_weights = torch.tensor([1/len(train_labels)]*len(CLASS_MAP)).to(device)
    criterion = WeightedFocalLoss(class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=30)
    scaler = torch.amp.GradScaler()

    best_acc = 0; patience = 10; patience_counter = 0
    idx2cls = {v:k for k,v in CLASS_MAP.items()}

    for epoch in range(50):
        model.train(); train_loss=0
        for imgs, morph, labels in train_loader:
            imgs, morph, labels = imgs.to(device), morph.to(device), labels.to(device)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda"):
                outputs = model(imgs, morph)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item()
        scheduler.step()

        # Validation
        model.eval(); preds, trues = [], []
        with torch.no_grad():
            for imgs, morph, labels in val_loader:
                imgs, morph, labels = imgs.to(device), morph.to(device), labels.to(device)
                outputs = model(imgs, morph)
                p = torch.argmax(outputs, 1)
                preds.extend(p.cpu().numpy()); trues.extend(labels.cpu().numpy())
        preds, trues = np.array(preds), np.array(trues)
        acc = (preds==trues).mean()*100
        print(f"Epoch {epoch+1} | Acc: {acc:.2f}%")

        if acc > best_acc:
            best_acc = acc; patience_counter = 0
            torch.save(model.state_dict(), "best_ensemble_model.pt")
            report = classification_report(trues, preds, target_names=[idx2cls[i] for i in range(len(CLASS_MAP))], digits=4)
            with open("best_ensemble_report.txt","w") as f: f.write(report)
            cm = confusion_matrix(trues, preds)
            save_cm(cm, [idx2cls[i] for i in range(len(CLASS_MAP))], "best_ensemble_cm.png")
            print("Best model updated")
        else:
            patience_counter += 1
        if patience_counter >= patience:
            print("Early stopping"); break

    print("Final Best Accuracy:", best_acc)

if __name__=="__main__":
    train()