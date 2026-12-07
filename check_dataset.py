import pandas as pd

# Load the dataset
df = pd.read_csv(
    "dataset/SMSSpamCollection",
    sep="\t",
    names=["label", "message"]
)

# Display first 5 messages
print(df.head())

# Display dataset information
print(df.info())

# Count spam and ham messages
print(df["label"].value_counts())