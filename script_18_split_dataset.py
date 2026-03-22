import pandas as pd
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("Labels.csv")

# Remove unnecessary column
if "Unnamed: 4" in df.columns:
    df.drop(columns=["Unnamed: 4"], inplace=True)

# Encode labels
df["label_numeric"] = df["Label"].map({"GON+": 1, "GON-": 0})

# Get unique patient IDs
patients = df["Patient"].unique()

# First split: Train + Temp (80%) / Test (20%)
train_patients, test_patients = train_test_split(
    patients,
    test_size=0.2,
    random_state=42
)

# Second split: Train (60%) / Validation (20%)
train_patients, val_patients = train_test_split(
    train_patients,
    test_size=0.25,  # 0.25 * 0.8 = 0.2
    random_state=42
)

# Create datasets
train_df = df[df["Patient"].isin(train_patients)]
val_df   = df[df["Patient"].isin(val_patients)]
test_df  = df[df["Patient"].isin(test_patients)]

# Save datasets
train_df.to_csv("train_dataset.csv", index=False)
val_df.to_csv("val_dataset.csv", index=False)
test_df.to_csv("test_dataset.csv", index=False)

print("Dataset split completed successfully.\n")

print("Training images:", len(train_df))
print("Validation images:", len(val_df))
print("Testing images:", len(test_df))

print("\nTraining patients:", train_df["Patient"].nunique())
print("Validation patients:", val_df["Patient"].nunique())
print("Testing patients:", test_df["Patient"].nunique())