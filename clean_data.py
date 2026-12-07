
import pandas as pd
from pathlib import Path

# Step 1: Dataset paths
DATA_PATH = Path("dataset/SMSSpamCollection")
OUTPUT_PATH = Path("dataset/cleaned_spam.csv")

# Step 2: Check file existence
if not DATA_PATH.exists():
    raise FileNotFoundError("Original dataset not found!")

# Step 3: Load original dataset
df = pd.read_csv(
    DATA_PATH,
    sep="\t",
    names=["label", "message"],
    encoding="utf-8"
)

print("Original Dataset Shape:", df.shape)

# Step 4: Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Step 5: Clean labels
df["label"] = df["label"].astype(str).str.strip().str.lower()

# Step 6: Handle messages
df["message"] = df["message"].fillna("").astype(str).str.strip()

# Step 7: Keep valid labels
df = df[df["label"].isin(["ham", "spam"])].copy()

# Step 8: Remove empty messages
df = df[df["message"] != ""].copy()

# Step 9: Check duplicate rows
print("\nDuplicate Rows:", df.duplicated().sum())

df = df.drop_duplicates().copy()

# Step 10: Check conflicting labels
conflicts = (
    df.groupby("message")["label"].nunique()
)

conflicting_messages = conflicts[conflicts > 1]

print("\nMessages with conflicting labels:",
      len(conflicting_messages))

# Step 11: Dataset summary
print("\nFinal Dataset Shape:", df.shape)

print("\nClass Distribution:")
print(df["label"].value_counts())

# Step 12: Save cleaned dataset
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)

print("\nCleaned dataset saved successfully!")
print("Location:", OUTPUT_PATH)
