# ===============================
# script_23_visualize_predictions_pytorch.py
# ===============================

import pandas as pd
import numpy as np
import os
import random
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import matplotlib.pyplot as plt

# ===============================
# 1. Dataset Class
# ===============================
class GlaucomaDataset(Dataset):
    def __init__(self, df, image_folder):
        self.df = df
        self.image_folder = image_folder

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.image_folder, row["Image Name"])
        img = Image.open(img_path).convert("RGB")
        img = img.resize((224, 224))
        img = np.array(img) / 255.0
        img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
        img_tensor = torch.tensor(img, dtype=torch.float32)
        label_tensor = torch.tensor(row["label_numeric"], dtype=torch.float32)
        return img_tensor, label_tensor, row["Image Name"]

# ===============================
# 2. Load Test Dataset
# ===============================
test_df = pd.read_csv("test_dataset.csv")
image_folder = "images_resized"
test_dataset = GlaucomaDataset(test_df, image_folder)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

# ===============================
# 3. Load Model
# ===============================
class CNNModel(nn.Module):
    def __init__(self):
        super(CNNModel, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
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
# 4. Generate Predictions
# ===============================
all_preds = []
all_probs = []
all_labels = []
all_image_names = []

with torch.no_grad():
    for imgs, labels, img_names in test_loader:
        imgs = imgs.to(device)
        outputs = model(imgs)
        probs = torch.sigmoid(outputs).squeeze().cpu().numpy()
        preds = (probs > 0.5).astype(int)

        all_probs.append(probs)
        all_preds.append(preds)
        all_labels.append(labels.item())
        all_image_names.append(img_names[0])

# ===============================
# 5. Map Labels
# ===============================
label_map = {1: "Glaucoma", 0: "Normal"}

def interpret_probability(prob):
    if prob >= 0.95:
        return "Very confident glaucoma"
    elif prob >= 0.70:
        return "Moderate confidence"
    elif prob >= 0.52:
        return "Uncertain prediction"
    else:
        return "Low probability of glaucoma"

# ===============================
# 6. Display First 10 Predictions
# ===============================
print("\nDisplaying first 10 predictions...")
for i in range(min(10, len(all_preds))):
    img_path = os.path.join(image_folder, all_image_names[i])
    img = Image.open(img_path)
    actual = all_labels[i]
    predicted = all_preds[i]
    probability = all_probs[i]
    plt.figure(figsize=(4,4))
    plt.imshow(img)
    plt.title(f"Actual: {label_map[actual]} | Predicted: {label_map[predicted]}\n"
              f"Prob: {probability:.2f} | {interpret_probability(probability)}")
    plt.axis("off")
    plt.show()

# ===============================
# 7. Identify Incorrect Predictions
# ===============================
incorrect_indices = [i for i, (a,p) in enumerate(zip(all_labels, all_preds)) if a != p]
print(f"Number of incorrect predictions: {len(incorrect_indices)}")

# ===============================
# 8. Display First 5 Incorrect Predictions
# ===============================
print("\nDisplaying first 5 incorrect predictions...")
for i in incorrect_indices[:5]:
    img_path = os.path.join(image_folder, all_image_names[i])
    img = Image.open(img_path)
    actual = all_labels[i]
    predicted = all_preds[i]
    probability = all_probs[i]
    plt.figure(figsize=(4,4))
    plt.imshow(img)
    plt.title(f"Actual: {label_map[actual]} | Predicted: {label_map[predicted]}\n"
              f"Prob: {probability:.2f} | {interpret_probability(probability)}")
    plt.axis("off")
    plt.show()

# ===============================
# 9. Show 5 Random Predictions
# ===============================
print("\nDisplaying 5 random predictions...")
random_indices = random.sample(range(len(all_preds)), min(5,len(all_preds)))
for i in random_indices:
    img_path = os.path.join(image_folder, all_image_names[i])
    img = Image.open(img_path)
    actual = all_labels[i]
    predicted = all_preds[i]
    probability = all_probs[i]
    plt.figure(figsize=(4,4))
    plt.imshow(img)
    plt.title(f"Actual: {label_map[actual]} | Predicted: {label_map[predicted]}\n"
              f"Prob: {probability:.2f} | {interpret_probability(probability)}")
    plt.axis("off")
    plt.show()