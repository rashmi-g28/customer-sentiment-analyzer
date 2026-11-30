"""Flask website for single-review and CSV sentiment analysis."""
import io
import json

import pandas as pd
from flask import Flask, jsonify, render_template, request

from sentiment_core import METRICS_PATH, SentimentClassifier

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024
classifier = SentimentClassifier()

MAX_ROWS = 5000
REVIEW_COLUMNS = (
    "review", "reviews", "review_text", "reviewtext", "text", "comment",
    "comments", "feedback", "content", "body", "description",
)


def pick_review_column(df: pd.DataFrame):
    """Return a known review-text column, or None when no match is found."""
    for col in df.columns:
        if str(col).strip().lower() in REVIEW_COLUMNS:
            return col
    return None


def _friendly_error(message: str, status: int):
    """Return a readable API error or render the matching friendly error page."""
    if request.path.startswith("/api/"):
        return jsonify(error=message), status
    return render_template("error.html", message=message, status=status), status


@app.get("/")
def home():
    """Render the review analyzer."""
    return render_template("index.html")


@app.post("/api/predict")
def predict():
    """Validate and classify one review, returning confidence percentages."""
    payload = request.get_json(silent=True)
    review = payload.get("review", "") if isinstance(payload, dict) else ""
    try:
        return jsonify(classifier.predict(review))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400


@app.post("/api/predict_csv")
def predict_csv():
    """Validate a CSV and return per-row predictions plus truncation notices."""
    file = request.files.get("file")
    if file is None or not file.filename:
        return jsonify(error="Please enter a review or choose a CSV file."), 400
    if not file.filename.lower().endswith(".csv"):
        return jsonify(error="Please upload a file with a .csv extension."), 400

    raw = file.read()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")

    try:
        df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False,
                         skip_blank_lines=False, on_bad_lines="error")
    except (pd.errors.EmptyDataError, pd.errors.ParserError, ValueError):
        return jsonify(error="The file is empty or could not be read as a CSV."), 400
    if len(df.columns) == 0:
        return jsonify(error="The CSV has no header row."), 400

    column = pick_review_column(df)
    if column is None:
        found = ", ".join(str(name) for name in df.columns)
        return jsonify(
            error=f"No review-text column was found. Columns found: {found}."
        ), 400
    if df.empty:
        return jsonify(error="The CSV has a header but no data rows."), 400

    row_count = len(df)
    truncated = row_count > MAX_ROWS
    if truncated:
        df = df.head(MAX_ROWS)

    reviews = [str(value) for value in df[column].tolist()]
    non_empty_reviews = [review for review in reviews if review.strip()]
    skipped = len(reviews) - len(non_empty_reviews)
    if not non_empty_reviews:
        return jsonify(
            error=f"No non-empty reviews were found in column '{column}'."
        ), 400

    predictions = classifier.predict_many_with_confidence(non_empty_reviews)
    results = [
        {
            "review": review,
            "sentiment": prediction["label"],
            "confidence": prediction["confidence"],
            "low_confidence": prediction["low_confidence"],
            "neutral_reason": prediction["neutral_reason"],
        }
        for review, prediction in zip(non_empty_reviews, predictions)
    ]
    notices = []
    if truncated:
        notices.append(f"CSV truncated to the first {MAX_ROWS} rows.")
    if skipped:
        notices.append(f"Skipped {skipped} row(s) with empty review cells.")
    return jsonify(
        column=str(column),
        results=results,
        skipped=skipped,
        truncated=truncated,
        notices=notices,
    )


@app.get("/metrics")
def metrics():
    """Render held-out model metrics, or explain how to generate them."""
    if not METRICS_PATH.is_file():
        return render_template("metrics.html", metrics=None, confusion_rows=[])

    metrics_data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    overall = metrics_data["test"]["with_gate"]["overall"]
    labels = metrics_data["labels"] if "labels" in metrics_data else [
        "negative", "neutral", "positive"]
    matrix = overall["confusion_matrix"]
    max_count = max((max(row) for row in matrix), default=0) or 1
    confusion_rows = [
        {
            "label": label,
            "cells": [
                {"count": int(count), "shade": round(float(count) / max_count, 2)}
                for count in row
            ],
        }
        for label, row in zip(labels, matrix)
    ]
    return render_template(
        "metrics.html", metrics=metrics_data, overall=overall,
        confusion_rows=confusion_rows)


@app.errorhandler(404)
def not_found(_error):
    """Show a friendly page for unknown routes."""
    return _friendly_error("That page could not be found.", 404)


@app.errorhandler(413)
def too_large(_error):
    """Explain that uploaded files are limited to 5 MB."""
    return _friendly_error("File too large. The maximum upload size is 5 MB.", 413)


@app.errorhandler(500)
def server_error(_error):
    """Hide internal details while logging server failures for maintainers."""
    app.logger.exception("Unhandled server error")
    return _friendly_error("Something went wrong. Please try again.", 500)


if __name__ == "__main__":
    app.run(debug=False)
    app.run(host="127.0.0.1", port=5000, debug=False, load_dotenv=False)
