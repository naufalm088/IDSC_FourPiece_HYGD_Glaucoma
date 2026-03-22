# ===============================
# evaluate_model_pytorch.py
# ===============================

import pandas as pd
import numpy as np
import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# ===============================
# 1. Dataset Class
# ===============================
class GlaucomaDataset(Dataset):
    def __init__(self, df, image_folder, transform=None):
        self.df = df
        self.image_folder = image_folder
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.image_folder, row["Image Name"])
        img = Image.open(img_path).convert("RGB")
        img = np.array(img) / 255.0
        img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
        img = torch.tensor(img, dtype=torch.float32)
        label = torch.tensor(row["label_numeric"], dtype=torch.float32)
        return img, label

# ===============================
# 2. Load Test Dataset
# ===============================
test_df = pd.read_csv("test_dataset.csv")
image_folder = "images_resized"

test_dataset = GlaucomaDataset(test_df, image_folder)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# ===============================
# 3. Load Trained Model
# ===============================
class CNNModel(nn.Module):
    def __init__(self):
        super(CNNModel, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128*28*28, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

model = CNNModel().to(device)
model.load_state_dict(torch.load("glaucoma_cnn_model.pth", map_location=device))
model.eval()

# ===============================
# 4. Evaluation
# ===============================
all_labels = []
all_preds = []
all_probs = []

with torch.no_grad():
    for imgs, labels in test_loader:
        imgs = imgs.to(device)
        labels = labels.to(device)
        outputs = model(imgs)
        probs = torch.sigmoid(outputs).squeeze()  # probabilitas
        preds = (probs > 0.5).float()             # label prediksi 0/1

        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

all_labels = np.array(all_labels)
all_preds = np.array(all_preds)
all_probs = np.array(all_probs)

# ===============================
# 5. Confusion Matrix & Classification Report
# ===============================
cm = confusion_matrix(all_labels, all_preds)
print("Confusion Matrix:\n", cm)
print("\nClassification Report:\n", classification_report(all_labels, all_preds, target_names=["Normal","Glaucoma"]))

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Normal','Glaucoma'],
            yticklabels=['Normal','Glaucoma'])
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")
plt.show()

# ===============================
# 6. Save Predictions to CSV
# ===============================
test_df["prediction"] = all_preds
test_df["probability"] = all_probs
test_df.to_csv("test_predictions.csv", index=False)
print("Predictions saved to test_predictions.csv")