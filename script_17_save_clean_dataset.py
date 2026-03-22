import pandas as pd

df = pd.read_csv("Labels.csv")

if "Unnamed: 4" in df.columns:
    df.drop(columns=["Unnamed: 4"], inplace=True)

df.to_csv("Labels_clean.csv", index=False)
print("CSV cleaned and saved as Labels_clean.csv")