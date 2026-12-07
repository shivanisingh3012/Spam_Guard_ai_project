import json


import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    make_scorer,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt


# STEP 1: Load dataset

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "preprocessed_spam.csv"
MODEL_DIR = BASE_DIR / "model" / "saved"

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

# Validate required columns
if not {"message", "label"}.issubset(df.columns):
    raise ValueError("Dataset must contain message and label columns.")

df = df[["message", "label"]].dropna()

df["message"] = df["message"].astype(str).str.strip()
df["label"] = df["label"].astype(str).str.strip().str.lower()

df = df[df["message"] != ""]

# Keep only recognized labels
df = df[df["label"].isin(["spam", "ham"])]

# Remove duplicate messages
df = df.drop_duplicates(subset=["message"])

if df["label"].nunique() != 2:
    raise ValueError("Dataset must contain both spam and ham labels.")

print("Dataset loaded successfully!")
print("Total messages:", len(df))
print("\nClass distribution:")
print(df["label"].value_counts())


# STEP 2: Prepare features and labels

X = df["message"]
y = df["label"]


# STEP 3: Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# STEP 4: Create models

models = {
    "Naive Bayes": Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=3000,
            ngram_range=(1, 2),
            sublinear_tf=True
        )),
        ("classifier", MultinomialNB())
    ]),

    "Logistic Regression": Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=3000,
            ngram_range=(1, 2),
            sublinear_tf=True
        )),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ))
    ])
}




# CROSS-VALIDATION

print("\nCROSS-VALIDATION RESULTS")

spam_f1_scorer = make_scorer(
    f1_score,
    pos_label="spam",
    zero_division=0
)

for name, pipeline in models.items():

    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=5,
        scoring=spam_f1_scorer,
        n_jobs=-1
    )

    print(f"\n{name}")
    print("Fold Scores:", scores.round(4))
    print("Mean F1 Score:", round(scores.mean(), 4))
    print("Standard Deviation:", round(scores.std(), 4))




# STEP 5: Train and compare models

results = {}
trained_models = {}

for name, pipeline in models.items():

    print(f"\nTraining {name}...")

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, pos_label="spam", zero_division=0
    )
    recall = recall_score(
        y_test, predictions, pos_label="spam", zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, pos_label="spam", zero_division=0
    )

    results[name] = {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    }

    trained_models[name] = pipeline

    print(f"\n{name} Results")
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))


# STEP 6: Compare models

results_df = pd.DataFrame(results).T

print("\nMODEL COMPARISON")
print(results_df.round(4))

# Choose model based on spam F1-score
best_model_name = results_df["F1 Score"].idxmax()
best_model = trained_models[best_model_name]

print("\nBest model:", best_model_name)


# STEP 7: Detailed evaluation

y_pred = best_model.predict(X_test)

print("\nCLASSIFICATION REPORT")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

print("\nCONFUSION MATRIX")
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["ham", "spam"]
)

print(cm)


# STEP 8: Confusion matrix graph

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Ham", "Spam"]
)

display.plot(cmap="Blues", values_format="d")
plt.title("SpamGuard AI - Confusion Matrix")
plt.tight_layout()

graph_path = BASE_DIR / "confusion_matrix.png"
plt.savefig(graph_path)
plt.close()


# STEP 9: Save best model

MODEL_DIR.mkdir(parents=True, exist_ok=True)

model_path = MODEL_DIR / "spam_model.joblib"

joblib.dump(best_model, model_path)

print("\nBest model saved successfully!")
print("Model:", best_model_name)
print("Location:", model_path)
print("Confusion matrix:", graph_path)



joblib.dump(best_model, model_path)

# STEP 10: Save evaluation metrics

metrics_data = {
    "model": best_model_name,
    "accuracy": results[best_model_name]["Accuracy"],
    "precision": results[best_model_name]["Precision"],
    "recall": results[best_model_name]["Recall"],
    "f1_score": results[best_model_name]["F1 Score"],
    "confusion_matrix": cm.tolist(),
    "labels": ["Ham", "Spam"],
    "test_samples": len(y_test)
}

metrics_path = MODEL_DIR / "evaluation_metrics.json"

with open(metrics_path, "w") as file:
    json.dump(metrics_data, file, indent=4)

print("Evaluation metrics saved:", metrics_path)
