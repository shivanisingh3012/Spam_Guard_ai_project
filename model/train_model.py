"""Train and evaluate the SpamGuard SMS classifier."""
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "dataset" / "preprocessed_spam.csv"
MODEL_DIR = BASE_DIR / "model" / "saved"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_PATH)[["message", "label"]].dropna()
df["message"] = df["message"].astype(str).str.strip().str.lower()
df["label"] = df["label"].astype(str).str.strip().str.lower()
df = df[(df.message != "") & df.label.isin(["ham", "spam"])].drop_duplicates("message")
X, y = df.message, df.label
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

def make_model():
    return Pipeline([
        ("features", FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                     max_features=12000, sublinear_tf=True,
                                     strip_accents="unicode")),
            ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5),
                                     min_df=2, max_features=18000,
                                     sublinear_tf=True, strip_accents="unicode")),
        ])),
        ("classifier", LogisticRegression(max_iter=1500, C=2.0,
                                           random_state=42)),
    ])

model = make_model()
# Favor fewer false alarms while keeping spam recall at or above 88% on
# out-of-fold training predictions. The held-out test split remains untouched
# until the final evaluation below.
MIN_SPAM_RECALL = 0.88
oof = cross_val_predict(model, X_train, y_train, cv=5, method="predict_proba", n_jobs=-1)
spam_index = list(sorted(y_train.unique())).index("spam")
oof_spam = oof[:, spam_index]
y_train_binary = (y_train == "spam").astype(int)
threshold_results = []
for candidate in [i / 100 for i in range(20, 61)]:
    candidate_predictions = (oof_spam >= candidate).astype(int)
    threshold_results.append((
        candidate,
        precision_score(y_train_binary, candidate_predictions, zero_division=0),
        recall_score(y_train_binary, candidate_predictions, zero_division=0),
        f1_score(y_train_binary, candidate_predictions, zero_division=0),
    ))
eligible_thresholds = [result for result in threshold_results
                       if result[2] >= MIN_SPAM_RECALL]
if eligible_thresholds:
    threshold = max(eligible_thresholds, key=lambda result: result[1:])[0]
else:
    threshold = max(threshold_results, key=lambda result: result[3])[0]
model.fit(X_train, y_train)
test_spam = model.predict_proba(X_test)[:, list(model.classes_).index("spam")]
predictions = (test_spam >= threshold).astype(int)
y_test_binary = (y_test == "spam").astype(int)
metrics = {
    "model": "Word + character TF-IDF Logistic Regression",
    "accuracy": float(accuracy_score(y_test_binary, predictions)),
    "precision": float(precision_score(y_test_binary, predictions, zero_division=0)),
    "recall": float(recall_score(y_test_binary, predictions, zero_division=0)),
    "f1_score": float(f1_score(y_test_binary, predictions, zero_division=0)),
    "spam_threshold": float(threshold),
    "confusion_matrix": confusion_matrix(y_test_binary, predictions, labels=[0, 1]).tolist(),
    "labels": ["Ham", "Spam"],
    "test_samples": int(len(y_test)),
}
joblib.dump(model, MODEL_DIR / "spam_model.joblib")
with (MODEL_DIR / "evaluation_metrics.json").open("w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=4)
display = ConfusionMatrixDisplay(confusion_matrix=np.asarray(metrics["confusion_matrix"]),
                                 display_labels=["Ham", "Spam"])
display.plot(cmap="Blues", values_format="d")
plt.title("SpamGuard AI — test set")
plt.tight_layout()
plt.savefig(BASE_DIR / "confusion_matrix.png")
plt.close()
print(json.dumps(metrics, indent=2))
