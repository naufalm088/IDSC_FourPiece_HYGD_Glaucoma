import pandas as pd
import os

df = pd.read_csv("train_dataset.csv")
image_folder = "images_resized"

missing_images = []

for img_name in df["Image Name"]:
    img_path = os.path.join(image_folder, img_name)
    if not os.path.exists(img_path):
        missing_images.append(img_name)

print("Total images checked:", len(df))
print("Missing images:", len(missing_images))

if len(missing_images) > 0:
    pd.DataFrame(missing_images, columns=["Missing Images"]).to_csv(
        "missing_images_report.csv",
        index=False
    )
    print("Missing image report saved.")
else:
    print("All image files exist.")