import csv
import json
import re
import string
from datetime import datetime
from pathlib import Path

import joblib
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "saved" / "spam_model.joblib"
METRICS_PATH = BASE_DIR / "model" / "saved" / "evaluation_metrics.json"
HISTORY_PATH = BASE_DIR / "prediction_history.csv"
model = joblib.load(MODEL_PATH)
with METRICS_PATH.open(encoding="utf-8") as file:
    evaluation_metrics = json.load(file)
SPAM_THRESHOLD = evaluation_metrics.get("spam_threshold", 0.5)

if not HISTORY_PATH.exists():
    with HISTORY_PATH.open("w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerow(["Date & Time", "Message", "Prediction"])


def clean_message(message):
    """Keep useful digits/URLs while normalizing text like the training pipeline."""
    message = message.lower().replace("’", "'")
    message = re.sub(r"https?://\S+|www\.\S+", " urltoken ", message)
    message = message.translate(str.maketrans("", "", string.punctuation.replace("@", "")))
    return " ".join(message.split())


def explain_message(original, cleaned, spam_score):
    """Combine model evidence with readable risk cues found in the original SMS."""
    reasons = []
    try:
        vectorizer = model.named_steps["features"]
        classifier = model.named_steps["classifier"]
        vector = vectorizer.transform([cleaned])
        contributions = vector.multiply(classifier.coef_[0]).toarray()[0]
        word_vectorizer = dict(vectorizer.transformer_list)["word"]
        names = word_vectorizer.get_feature_names_out()
        generic_words = {"your", "now", "been", "are", "for", "you", "the", "and", "with", "from", "that", "this", "have"}
        ranked = sorted(((contributions[i], names[i]) for i in range(len(names))
                         if contributions[i] > 0 and len(names[i]) > 3
                         and names[i] not in generic_words), reverse=True) if spam_score >= SPAM_THRESHOLD else []
        for _, term in ranked:
            readable = term.replace("word__", "").replace("char__", "")
            if readable and readable not in reasons:
                reasons.append(f"Spam-associated wording: “{readable}”")
            if len(reasons) == 3:
                break
    except (AttributeError, KeyError, IndexError, ValueError):
        pass

    cues = [
        (r"https?://|www\.", "Contains a web link; check its destination before opening."),
        (r"\b(verify|update|suspend|locked|unusual activity|login)\b", "Uses account or security language that can pressure recipients to act."),
        (r"\b(claim|won|winner|prize|reward|free|congratulations)\b", "Promises a prize, reward, or free offer."),
        (r"\b(urgent|immediately|limited time|act now|expires today)\b", "Creates urgency or pressure to respond quickly."),
        (r"\b(call|text|reply)\s+(now|today)|\bclick\s+(here|now)\b", "Pushes for a quick reply or click."),
        (r"\b\d{1,3}%\s*(off|discount)|\$\s?\d+|\b\d+\s?(dollars|pounds|euros)\b", "Mentions a money offer or discount."),
    ]
    for pattern, explanation in cues:
        if re.search(pattern, original, re.IGNORECASE) and explanation not in reasons:
            reasons.append(explanation)
    if not reasons:
        reasons.append("No strong spam signals were found; the classification follows the overall wording pattern.")
    if abs(spam_score - SPAM_THRESHOLD) <= 0.08:
        reasons.append("The spam score is close to the decision line; verify the sender before acting.")
    return reasons[:4]


@app.route("/")
def home():
    return render_template("index.html")


def read_history():
    with HISTORY_PATH.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


@app.route("/metrics")
def show_metrics():
    records = read_history()
    return render_template("metrics.html", metrics=evaluation_metrics,
                           total_spam=sum(r["Prediction"] == "SPAM" for r in records),
                           total_ham=sum(r["Prediction"] == "HAM" for r in records),
                           total_review=sum(r["Prediction"] == "REVIEW" for r in records))


@app.route("/predict", methods=["POST"])
def predict():
    if not request.is_json:
        return jsonify(error="Please send JSON data"), 400
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Invalid JSON data"), 400
    message = data.get("message", "")
    if not isinstance(message, str):
        return jsonify(error="Message must be text"), 400
    if not message.strip():
        return jsonify(error="Please enter a message"), 400
    cleaned = clean_message(message)
    probabilities = model.predict_proba([cleaned])[0]
    spam_index = list(model.classes_).index("spam")
    spam_score = float(probabilities[spam_index])
    account_context = re.search(
        r"\b(account|bank|payment|card|security|password|verify|login|transaction)\b",
        message, re.I,
    )
    account_action = re.search(
        r"\b(verify|update|confirm|login|click|visit|restore|suspended|locked|unblock)\b",
        message, re.I,
    )
    has_link = re.search(
        r"https?://|www\.|(?<!@)\b[\w-]+(?:\.[\w-]+)*\.(?:com|net|org|io|in|co|uk)\b(?:/\S*)?",
        message, re.I,
    )
    review_required = bool(account_context and account_action and has_link)
    # Account-action links need a human check: legitimate notices and phishing
    # texts can look similar, so don't present this combination as confirmed spam.
    prediction = ("REVIEW" if review_required else
                  "SPAM" if spam_score >= SPAM_THRESHOLD else "HAM")
    confidence = max(spam_score, 1 - spam_score)
    reasons = explain_message(message, cleaned, spam_score)
    if review_required:
        reasons.insert(0, "This account-related link could be legitimate or deceptive; verify it in the official app or website.")
        reasons = reasons[:4]
    with HISTORY_PATH.open("a", newline="", encoding="utf-8") as file:
        csv.writer(file).writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), message, prediction])
    return jsonify(message=message, prediction=prediction,
                   confidence=round(confidence * 100, 2), spam_probability=round(spam_score * 100, 2),
                   reasons=reasons)


@app.route("/history")
def history():
    records = read_history()
    return render_template("history.html", records=records,
                           total_spam=sum(r["Prediction"] == "SPAM" for r in records),
                           total_ham=sum(r["Prediction"] == "HAM" for r in records),
                           total_review=sum(r["Prediction"] == "REVIEW" for r in records),
                           total=len(records))


if __name__ == "__main__":
    app.run(debug=True)
