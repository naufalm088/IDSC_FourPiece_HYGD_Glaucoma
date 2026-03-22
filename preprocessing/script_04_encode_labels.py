import pandas as pd

df = pd.read_csv("Labels_filtered.csv")

df["label_numeric"] = df["Label"].map({
    "GON+": 1,
    "GON-": 0
})

df.to_csv("glaucoma_clean_dataset.csv", index=False)

print("Final clean dataset saved.")