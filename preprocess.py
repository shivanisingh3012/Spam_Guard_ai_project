import pandas as pd
import string

# Load cleaned dataset
df = pd.read_csv("dataset/cleaned_spam.csv")

print("Original dataset shape:", df.shape)

# Handle missing values
df = df.dropna(subset=["label"]).copy()
df["message"] = df["message"].fillna("").astype(str)

# Convert messages into lowercase
df["message"] = df["message"].str.lower()

# Remove punctuation
df["message"] = df["message"].apply(
    lambda text: text.translate(
        str.maketrans("", "", string.punctuation)
    )
)

# Remove extra spaces
df["message"] = df["message"].str.strip()
df["message"] = df["message"].str.replace(
    r"\s+", " ", regex=True
)

# Remove empty messages
df = df[df["message"] != ""].copy()

# Save preprocessed dataset
df.to_csv("dataset/preprocessed_spam.csv", index=False)

print("\nPreprocessing completed!")
print("Final dataset shape:", df.shape)
print("\nClass distribution:")
print(df["label"].value_counts())
print("\nPreprocessed dataset saved successfully!")