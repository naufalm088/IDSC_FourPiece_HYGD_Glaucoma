import pandas as pd

df = pd.read_csv("Labels_clean.csv")

filtered_df = df[df["Quality Score"] >= 5]

filtered_df.to_csv("Labels_filtered.csv", index=False)

print("Original:", len(df))
print("Filtered:", len(filtered_df))