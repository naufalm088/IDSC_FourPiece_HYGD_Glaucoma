import pandas as pd
import os
from PIL import Image

df = pd.read_csv("Labels_clean.csv")

input_folder = "images"
output_folder = "images_resized"

os.makedirs(output_folder, exist_ok=True)

for _, row in df.iterrows():
    img_path = os.path.join(input_folder, row["Image Name"])
    save_path = os.path.join(output_folder, row["Image Name"])

    img = Image.open(img_path).convert("RGB")
    img = img.resize((224, 224))
    img.save(save_path)

print("Images resized to 224x224 and converted to RGB.")