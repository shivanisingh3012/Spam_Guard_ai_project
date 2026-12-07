
import pandas as pd
from pathlib import Path

# Step 1: Load dataset
DATA_PATH = Path("dataset/preprocessed_spam.csv")

df = pd.read_csv(DATA_PATH)

# Step 2: Validate columns
required_columns = {"message", "label"}

if not required_columns.issubset(df.columns):
    raise ValueError("Dataset must contain message and label columns.")

# Step 3: Handle missing values
df["message"] = df["message"].fillna("").astype(str)
df["label"] = df["label"].fillna("").astype(str).str.strip().str.lower()

# Step 4: Remove empty messages
df = df[df["message"].str.strip() != ""].copy()

# Step 5: Remove invalid labels
df = df[df["label"].isin(["ham", "spam"])].copy()

# Step 6: Remove duplicate messages
df = df.drop_duplicates(subset=["message"])

# Step 7: Reset index
df = df.reset_index(drop=True)

# Step 8: Dataset information
print("\nSpamGuard AI - Dataset Analysis")

print("\nTotal messages:", len(df))
print("\nDataset shape:", df.shape)

print("\nMissing values:")
print(df.isnull().sum())

print("\nClass distribution:")
print(df["label"].value_counts())

print("\nSample messages:")
print(df.head())

# Step 9: Save cleaned dataset
OUTPUT_PATH = Path("dataset/cleaned_spam.csv")
df.to_csv(OUTPUT_PATH, index=False)

print("\nCleaned dataset saved successfully!")
