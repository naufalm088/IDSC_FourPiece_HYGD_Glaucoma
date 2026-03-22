import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("glaucoma_clean_dataset.csv")

patients = df["Patient"].unique()

train_pat, temp_pat = train_test_split(
    patients, test_size=0.3, random_state=42
)
val_pat, test_pat = train_test_split(
    temp_pat, test_size=0.5, random_state=42
)

train_df = df[df["Patient"].isin(train_pat)]
val_df   = df[df["Patient"].isin(val_pat)]
test_df  = df[df["Patient"].isin(test_pat)]

train_df.to_csv("datasets/train.csv", index=False)
val_df.to_csv("datasets/val.csv", index=False)
test_df.to_csv("datasets/test.csv", index=False)

print("Train / Val / Test split completed.")