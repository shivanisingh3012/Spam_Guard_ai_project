import csv
from datetime import datetime






from flask import Flask, request, jsonify, render_template
import joblib
import string
import json
from pathlib import Path


app = Flask(__name__)

# Load trained model
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "saved" / "spam_model.joblib"
# Prediction History File
HISTORY_PATH = BASE_DIR / "prediction_history.csv"
model = joblib.load(MODEL_PATH)


# Load evaluation metrics
METRICS_PATH = BASE_DIR / "model" / "saved" / "evaluation_metrics.json"

with open(METRICS_PATH, "r") as file:
    evaluation_metrics = json.load(file)


# Create history file if it does not exist
if not HISTORY_PATH.exists():
    with open(HISTORY_PATH, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "Date & Time",
            "Message",
            "Prediction"
        ])    


# Text preprocessing function
def clean_message(message):
    message = message.lower()

    message = message.translate(
        str.maketrans("", "", string.punctuation)
    )

    message = " ".join(message.split())

    return message

# Home Route
@app.route("/")
def home():
    return render_template("index.html")



# Performance Dashboard Route
@app.route("/metrics")
def show_metrics():

    records = []

    with open(HISTORY_PATH, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        records = list(reader)

    total_spam = sum(
        1 for record in records
        if record["Prediction"] == "SPAM"
    )

    total_ham = sum(
        1 for record in records
        if record["Prediction"] == "HAM"
    )

    return render_template(
        "metrics.html",
        metrics=evaluation_metrics,
        total_spam=total_spam,
        total_ham=total_ham
    )



# Prediction Route
@app.route("/predict", methods=["POST"])
def predict():

    # Check JSON request
    if not request.is_json:
        return jsonify({
            "error": "Please send JSON data"
        }), 400

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({
            "error": "Invalid JSON data"
        }), 400

    message = data.get("message", "")

    # Check message type
    if not isinstance(message, str):
        return jsonify({
            "error": "Message must be text"
        }), 400

    if not message.strip():
        return jsonify({
            "error": "Please enter a message"
        }), 400

    # Clean message
    cleaned_message = clean_message(message)

    # Predict
    prediction = model.predict([cleaned_message])[0]
    probabilities = model.predict_proba([cleaned_message])[0]

    confidence = round(max(probabilities) * 100, 2)

    # Save prediction history
    with open(HISTORY_PATH, "a", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            message,
            str(prediction).upper()
        ])

    # Return JSON response
    return jsonify({
        "message": cleaned_message,
        "prediction": str(prediction).upper(),
        "confidence": confidence
    })

# Prediction History Route
@app.route("/history")
def history():

    records = []

    with open(HISTORY_PATH, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        records = list(reader)

    total_spam = sum(
        1 for record in records
        if record["Prediction"] == "SPAM"
    )

    total_ham = sum(
        1 for record in records
        if record["Prediction"] == "HAM"
    )

    return render_template(
        "history.html",
        records=records,
        total_spam=total_spam,
        total_ham=total_ham,
        total=len(records)
    )


    # Save prediction history
    with open(HISTORY_PATH, "a", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            message,
            str(prediction).upper()
        ])
 
             

        return jsonify({
            "message": cleaned_message,
            "prediction": str(prediction).upper()
        })


if __name__ == "__main__":
    app.run(debug=True)