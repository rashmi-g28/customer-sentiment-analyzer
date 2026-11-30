"""
Core review cleaning, training, evaluation, and prediction.

The training pipeline uses source-aware splits, cross-validated model selection,
and an optional VADER neutral gate tuned only on a validation split.
"""
from __future__ import annotations

import html
import json
import pathlib
import re
import sys
import urllib.request
import zipfile
from typing import Any, Dict, List, Optional, Tuple

if sys.version_info < (3, 13) and "pathlib._local" not in sys.modules:
    sys.modules["pathlib._local"] = pathlib

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from fetch_data import fetch_external_reviews

BASE = pathlib.Path(__file__).parent
DATA_DIR = BASE / "data"
MODEL_PATH = BASE / "model.joblib"
METRICS_PATH = BASE / "metrics.json"
NLTK_DATA_DIR = DATA_DIR / "nltk_data"
LABELS = ["negative", "neutral", "positive"]
MAX_CHARS = 5000
LOW_CONFIDENCE_THRESHOLD = 0.55
RANDOM_STATE = 42
MAX_PER_SOURCE_CLASS = 500
VALIDATION_SIZE = 0.2
VADER_THRESHOLDS = (0.0, 0.05, 0.1)
NEUTRAL_THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.01)

DATA_URLS = {
    "tweets.csv": "https://raw.githubusercontent.com/richardcsuwandi/airline-sentiment/master/tweets.csv",
    "movie_reviews.zip": "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/movie_reviews.zip",
}
SOURCE_NAMES = {
    "airline_tweets": "Twitter US Airline Sentiment",
    "movie_reviews": "NLTK movie_reviews",
    "yelp_review_full": "Yelp Review Full",
    "tweeteval_sentiment": "TweetEval sentiment",
}
MODEL_NAMES = ("LogisticRegression", "Calibrated LinearSVC", "ComplementNB")

_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION = re.compile(r"(?<!\w)@\w+")
_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")
_REPEATED = re.compile(r"(\w)\1{2,}", re.IGNORECASE)
_NEGATION = re.compile(r"\b(?:not|no|never)\b|n't\b", re.IGNORECASE)
_WORD = re.compile(r"\w+", re.UNICODE)
_NEGATION_PREFIX = re.compile(r"\bNOT_")


def clean_text(text: str) -> str:
    """Normalize text consistently, retaining negation, hashtags' words, and emoji."""
    text = html.unescape(str(text)).lower()
    text = _TAG.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _MENTION.sub(" ", text)
    text = text.replace("#", "")
    text = _REPEATED.sub(r"\1\1", text)

    tokens = text.split()
    normalized = []
    negated_words_left = 0
    for token in tokens:
        if _NEGATION.search(token):
            normalized.append(token)
            negated_words_left = 3
            continue
        word = _WORD.search(token)
        if negated_words_left and word:
            token = token[:word.start()] + "NOT_" + token[word.start():]
            negated_words_left -= 1
        normalized.append(token)
    return _WS.sub(" ", " ".join(normalized)).strip()


def ensure_data() -> None:
    """Download the existing airline and NLTK movie corpora if they are missing."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in DATA_URLS.items():
        destination = DATA_DIR / name
        if not destination.exists():
            print(f"Downloading {name} ...")
            request = urllib.request.Request(
                url, headers={"User-Agent": "CustomerReviewSentimentDemo/1.0"})
            with urllib.request.urlopen(request, timeout=60) as response:
                destination.write_bytes(response.read())
    if not (DATA_DIR / "movie_reviews").exists():
        with zipfile.ZipFile(DATA_DIR / "movie_reviews.zip") as archive:
            archive.extractall(DATA_DIR)


def load_airline() -> pd.DataFrame:
    """Load airline tweets and keep their original dataset source."""
    frame = pd.read_csv(DATA_DIR / "tweets.csv", usecols=["text", "airline_sentiment"])
    frame = frame.rename(columns={"airline_sentiment": "label"})
    frame["source"] = "airline_tweets"
    return frame[["text", "label", "source"]]


def load_movie_reviews() -> pd.DataFrame:
    """Load NLTK's published positive/negative movie-review text files."""
    rows = []
    for label, folder in (("positive", "pos"), ("negative", "neg")):
        for path in sorted((DATA_DIR / "movie_reviews" / folder).glob("*.txt")):
            rows.append({
                "text": path.read_text(encoding="latin-1", errors="ignore"),
                "label": label,
                "source": "movie_reviews",
            })
    return pd.DataFrame(rows, columns=["text", "label", "source"])


def _cap_source_classes(frame: pd.DataFrame) -> pd.DataFrame:
    """Cap each source/label group at the fixed per-class training limit."""
    selected = []
    for (_, _), group in frame.groupby(["source", "label"], sort=True):
        count = min(len(group), MAX_PER_SOURCE_CLASS)
        selected.append(group.sample(n=count, random_state=RANDOM_STATE))
    return pd.concat(selected, ignore_index=True)


def _joint_stratified_split(
    frame: pd.DataFrame, test_size: float, random_state: int
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split every label/source group so each source is represented on both sides."""
    rng = np.random.RandomState(random_state)
    train_positions = []
    test_positions = []
    for _, group_positions in frame.groupby(["label", "source"], sort=True).indices.items():
        positions = rng.permutation(group_positions)
        if len(positions) < 2:
            raise ValueError("Each label/source group needs at least two rows to split.")
        test_count = max(1, int(round(len(positions) * test_size)))
        test_count = min(test_count, len(positions) - 1)
        test_positions.extend(positions[:test_count])
        train_positions.extend(positions[test_count:])
    return (
        frame.iloc[sorted(train_positions)].reset_index(drop=True),
        frame.iloc[sorted(test_positions)].reset_index(drop=True),
    )


def _joint_stratified_folds(frame: pd.DataFrame, n_splits: int = 5) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Build deterministic CV folds stratified jointly by source and sentiment."""
    rng = np.random.RandomState(RANDOM_STATE)
    assignments = np.full(len(frame), -1, dtype=int)
    for _, group_positions in frame.groupby(["label", "source"], sort=True).indices.items():
        positions = rng.permutation(group_positions)
        if len(positions) < n_splits:
            raise ValueError(
                f"Need at least {n_splits} examples in every label/source group for CV.")
        for fold, bucket in enumerate(np.array_split(positions, n_splits)):
            assignments[bucket] = fold
    return [
        (np.flatnonzero(assignments != fold), np.flatnonzero(assignments == fold))
        for fold in range(n_splits)
    ]


def build_pipeline(
    model_name: str = "LogisticRegression",
    hyperparameters: Optional[Dict[str, Any]] = None,
) -> Pipeline:
    """Build the required word/character feature union and chosen classifier."""
    hyperparameters = hyperparameters or {}
    features = FeatureUnion([
        ("word", TfidfVectorizer(
            ngram_range=(1, 2), sublinear_tf=True, min_df=2)),
        ("char", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=3)),
    ])

    if model_name == "LogisticRegression":
        classifier = LogisticRegression(
            C=float(hyperparameters.get("C", 1.0)),
            class_weight="balanced",
            max_iter=3000,
        )
    elif model_name == "Calibrated LinearSVC":
        svc = LinearSVC(
            C=float(hyperparameters.get("C", 1.0)),
            class_weight="balanced",
            max_iter=5000,
        )
        classifier = CalibratedClassifierCV(
            estimator=svc, method="sigmoid", cv=2)
    elif model_name == "ComplementNB":
        classifier = ComplementNB(alpha=float(hyperparameters.get("alpha", 1.0)))
    else:
        raise ValueError(f"Unknown classifier: {model_name}")
    return Pipeline(
        [("features", features), ("classifier", classifier)],
        memory=joblib.Memory(location=DATA_DIR / "pipeline_cache", verbose=0),
    )


def load_vader_analyzer():
    """Load VADER, downloading its published lexicon to data/ if needed."""
    try:
        import nltk
        from nltk.sentiment.vader import SentimentIntensityAnalyzer

        NLTK_DATA_DIR.mkdir(parents=True, exist_ok=True)
        nltk.data.path.insert(0, str(NLTK_DATA_DIR))
        try:
            nltk.data.find("sentiment/vader_lexicon.zip")
        except LookupError:
            downloaded = nltk.download(
                "vader_lexicon", download_dir=str(NLTK_DATA_DIR), quiet=True)
            if not downloaded:
                raise LookupError("nltk.download('vader_lexicon') returned false")
        return SentimentIntensityAnalyzer()
    except Exception as exc:
        print(f"VADER unavailable ({type(exc).__name__}: {exc}); neutral gate disabled.")
        return None


def _raw_predictions(probabilities: np.ndarray, classes: List[str]) -> List[str]:
    """Convert model probability rows into their highest-probability labels."""
    return [classes[int(index)] for index in np.argmax(probabilities, axis=1)]


def _gate_mask(
    texts: List[str],
    probabilities: np.ndarray,
    classes: List[str],
    analyzer,
    t_vader: float,
    tau: float,
    vader_compounds: Optional[List[float]] = None,
) -> List[bool]:
    """Return whether each row meets VADER's no-opinion and model-confidence gate."""
    class_index = {label: index for index, label in enumerate(classes)}
    mask = []
    for index, (text, row) in enumerate(zip(texts, probabilities)):
        if vader_compounds is None:
            vader_text = _NEGATION_PREFIX.sub("", text)
            compound = analyzer.polarity_scores(vader_text)["compound"]
        else:
            compound = vader_compounds[index]
        no_opinion = compound == 0.0 or abs(compound) < t_vader
        top_polarity_probability = max(
            float(row[class_index["negative"]]), float(row[class_index["positive"]]))
        mask.append(no_opinion and top_polarity_probability < tau)
    return mask


def _predictions_with_gate(
    texts: List[str],
    probabilities: np.ndarray,
    classes: List[str],
    analyzer,
    gate: Dict[str, Any],
    vader_compounds: Optional[List[float]] = None,
) -> Tuple[List[str], List[bool]]:
    """Apply configured neutral overrides to model predictions."""
    labels = _raw_predictions(probabilities, classes)
    if not gate.get("enabled") or analyzer is None:
        return labels, [False] * len(labels)
    mask = _gate_mask(
        texts, probabilities, classes, analyzer,
        float(gate["t_vader"]), float(gate["tau"]), vader_compounds)
    gated_labels = [
        "neutral" if should_gate else label
        for label, should_gate in zip(labels, mask)
    ]
    return gated_labels, mask


def _score_predictions(y_true: List[str], y_pred: List[str]) -> Dict[str, Any]:
    """Calculate accuracy, class scores, support, macro F1, and confusion matrix."""
    report = classification_report(
        y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "per_class": {
            label: {
                "precision": round(float(report[label]["precision"]), 4),
                "recall": round(float(report[label]["recall"]), 4),
                "f1": round(float(report[label]["f1-score"]), 4),
                "support": int(report[label]["support"]),
            }
            for label in LABELS
        },
        "confusion_matrix": [
            [int(value) for value in row]
            for row in confusion_matrix(y_true, y_pred, labels=LABELS)
        ],
    }


def _score_by_source(frame: pd.DataFrame, predictions: List[str]) -> Dict[str, Any]:
    """Calculate source-level metrics and neutral recall where neutral is labeled."""
    scored = frame[["label", "source"]].copy()
    scored["prediction"] = predictions
    results = {}
    neutral_recall = {}
    for source, group in scored.groupby("source", sort=True):
        present_labels = [label for label in LABELS if label in set(group["label"])]
        all_report = classification_report(
            group["label"], group["prediction"],
            labels=LABELS, output_dict=True, zero_division=0)
        macro_report = classification_report(
            group["label"], group["prediction"],
            labels=present_labels, output_dict=True, zero_division=0)
        results[source] = {
            "accuracy": round(float(accuracy_score(group["label"], group["prediction"])), 4),
            "macro_f1": round(float(macro_report["macro avg"]["f1-score"]), 4),
            "classes_evaluated": present_labels,
            "samples": int(len(group)),
            "per_class": {
                label: {
                    "precision": round(float(all_report[label]["precision"]), 4),
                    "recall": round(float(all_report[label]["recall"]), 4),
                    "f1": round(float(all_report[label]["f1-score"]), 4),
                    "support": int(all_report[label]["support"]),
                }
                for label in LABELS
            },
        }
        neutral_support = int((group["label"] == "neutral").sum())
        neutral_recall[source] = (
            round(float(all_report["neutral"]["recall"]), 4)
            if neutral_support else None
        )
    return {"by_source": results, "neutral_recall_by_source": neutral_recall}


def _evaluation_bundle(frame: pd.DataFrame, predictions: List[str]) -> Dict[str, Any]:
    """Combine overall and per-source held-out test metrics."""
    overall = _score_predictions(frame["label"].tolist(), predictions)
    source_scores = _score_by_source(frame, predictions)
    return {"overall": overall, **source_scores}


def _tune_neutral_gate(
    validation: pd.DataFrame,
    probabilities: np.ndarray,
    classes: List[str],
    analyzer,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Choose VADER thresholds on validation data without harming key recalls."""
    labels = validation["label"].tolist()
    texts = validation["text"].tolist()
    baseline_predictions = _raw_predictions(probabilities, classes)
    vader_compounds = [
        analyzer.polarity_scores(_NEGATION_PREFIX.sub("", text))["compound"]
        for text in texts
    ]
    baseline = _score_predictions(labels, baseline_predictions)
    baseline_recall = {
        label: baseline["per_class"][label]["recall"]
        for label in ("negative", "positive")
    }
    best_config = None
    best_score = baseline["macro_f1"]
    for t_vader in VADER_THRESHOLDS:
        for tau in NEUTRAL_THRESHOLDS:
            candidate = {"enabled": True, "t_vader": t_vader, "tau": tau}
            gated_predictions, _ = _predictions_with_gate(
                texts, probabilities, classes, analyzer, candidate, vader_compounds)
            scores = _score_predictions(labels, gated_predictions)
            recall_ok = all(
                scores["per_class"][label]["recall"] >= baseline_recall[label] - 0.02
                for label in ("negative", "positive")
            )
            accuracy_ok = scores["accuracy"] >= baseline["accuracy"] - 0.02
            if (recall_ok and accuracy_ok and scores["macro_f1"] > best_score):
                best_score = scores["macro_f1"]
                best_config = {
                    **candidate,
                    "validation_macro_f1_without_gate": baseline["macro_f1"],
                    "validation_macro_f1_with_gate": scores["macro_f1"],
                    "validation_accuracy_without_gate": baseline["accuracy"],
                    "validation_accuracy_with_gate": scores["accuracy"],
                }
    if best_config is None:
        return {
            "enabled": False,
            "reason": "No threshold improved validation macro F1 within the accuracy and recall limits.",
        }, {
            "without_gate": baseline,
            "with_gate": baseline,
        }

    chosen_predictions, _ = _predictions_with_gate(
        texts, probabilities, classes, analyzer, best_config, vader_compounds)
    return best_config, {
        "without_gate": baseline,
        "with_gate": _score_predictions(labels, chosen_predictions),
    }


def _compare_and_tune_models(
    fit: pd.DataFrame, folds: List[Tuple[np.ndarray, np.ndarray]]
) -> Tuple[str, Dict[str, Any], List[Dict[str, Any]]]:
    """Compare all requested estimators and grid-search the top CV candidate."""
    scoring = {"macro_f1": "f1_macro", "accuracy": "accuracy"}
    comparison = []
    for model_name in MODEL_NAMES:
        result = cross_validate(
            build_pipeline(model_name),
            fit["text"],
            fit["label"],
            cv=folds,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )
        comparison.append({
            "model": model_name,
            "baseline_cv_macro_f1": round(float(np.mean(result["test_macro_f1"])), 4),
            "baseline_cv_accuracy": round(float(np.mean(result["test_accuracy"])), 4),
        })

    top_candidate = sorted(
        comparison,
        key=lambda row: row["baseline_cv_macro_f1"],
        reverse=True,
    )[0]
    search_spaces = {
        "LogisticRegression": {"classifier__C": [0.3, 1.0, 3.0, 10.0]},
        "Calibrated LinearSVC": {"classifier__estimator__C": [0.3, 1.0, 3.0, 10.0]},
        "ComplementNB": {"classifier__alpha": [0.1, 0.5, 1.0, 2.0]},
    }
    tuned = {}
    row = top_candidate
    model_name = row["model"]
    search = GridSearchCV(
        build_pipeline(model_name),
        param_grid=search_spaces[model_name],
        scoring=scoring,
        refit="macro_f1",
        cv=folds,
        n_jobs=1,
        error_score="raise",
    )
    search.fit(fit["text"], fit["label"])
    best_index = int(search.best_index_)
    score = round(float(search.cv_results_["mean_test_macro_f1"][best_index]), 4)
    accuracy = round(float(search.cv_results_["mean_test_accuracy"][best_index]), 4)
    hyperparameters = {
        name.split("__")[-1]: value
        for name, value in search.best_params_.items()
    }
    row["cv_macro_f1"] = score
    row["cv_accuracy"] = accuracy
    row["grid_search_best_hyperparameters"] = hyperparameters
    tuned[model_name] = {"score": score, "hyperparameters": hyperparameters}

    for row in comparison:
        row.setdefault("cv_macro_f1", row["baseline_cv_macro_f1"])
        row.setdefault("cv_accuracy", row["baseline_cv_accuracy"])
        row.setdefault("grid_search_best_hyperparameters", {})

    chosen = max(comparison, key=lambda row: row["cv_macro_f1"])
    return chosen["model"], tuned.get(chosen["model"], {}).get("hyperparameters", {}), sorted(
        comparison, key=lambda row: row["cv_macro_f1"], reverse=True)


def _dataset_metadata(
    full: pd.DataFrame, training: pd.DataFrame, test: pd.DataFrame
) -> List[Dict[str, Any]]:
    """Summarize source names, sample counts, and label distributions."""
    results = []
    for source, group in full.groupby("source", sort=True):
        results.append({
            "source": source,
            "name": SOURCE_NAMES.get(source, source),
            "samples": int(len(group)),
            "training_samples": int((training["source"] == source).sum()),
            "test_samples": int((test["source"] == source).sum()),
            "class_counts": {
                label: int((group["label"] == label).sum())
                for label in LABELS
            },
        })
    return results


def _report_text(
    comparison: List[Dict[str, Any]],
    model_name: str,
    hyperparameters: Dict[str, Any],
    gate: Dict[str, Any],
    test_without: Dict[str, Any],
    test_with: Dict[str, Any],
) -> str:
    """Format the model comparison, gate decision, and final test metrics."""
    lines = [
        "5-fold CV model comparison (training data only):",
        "Model | CV macro F1 | CV accuracy | Tuned hyperparameters",
    ]
    for row in comparison:
        lines.append(
            f"{row['model']} | {row['cv_macro_f1']:.4f} | {row['cv_accuracy']:.4f} "
            f"| {row['grid_search_best_hyperparameters']}"
        )
    lines.extend([
        f"Chosen model: {model_name} {hyperparameters}",
        f"Neutral gate: {gate}",
        "Held-out test metrics (without gate): "
        f"accuracy={test_without['overall']['accuracy']:.4f}, "
        f"macro_f1={test_without['overall']['macro_f1']:.4f}, "
        f"neutral_f1={test_without['overall']['per_class']['neutral']['f1']:.4f}",
        "Held-out test metrics (with gate): "
        f"accuracy={test_with['overall']['accuracy']:.4f}, "
        f"macro_f1={test_with['overall']['macro_f1']:.4f}, "
        f"neutral_f1={test_with['overall']['per_class']['neutral']['f1']:.4f}",
        "Per-class test metrics (with gate):",
        "Class | Precision | Recall | F1 | Support",
    ])
    for label in LABELS:
        scores = test_with["overall"]["per_class"][label]
        lines.append(
            f"{label} | {scores['precision']:.4f} | {scores['recall']:.4f} "
            f"| {scores['f1']:.4f} | {scores['support']}"
        )
    lines.extend([
        "Confusion matrix (rows=true, columns=predicted):",
        str(test_with["overall"]["confusion_matrix"]),
        "Per-source test accuracy / macro F1 (with gate):",
    ])
    for source, scores in test_with["by_source"].items():
        lines.append(
            f"{SOURCE_NAMES.get(source, source)}: "
            f"accuracy={scores['accuracy']:.4f}, macro_f1={scores['macro_f1']:.4f}, "
            f"neutral_recall={test_with['neutral_recall_by_source'][source]}"
        )
    return "\n".join(lines)


def train_and_save(use_movie_reviews: bool = True) -> Tuple[Pipeline, str]:
    """Select and fit a calibrated-probability classifier; save model and metrics."""
    ensure_data()
    airline = load_airline()
    movie_reviews = load_movie_reviews() if use_movie_reviews else pd.DataFrame(
        columns=["text", "label", "source"])
    external_reviews, download_failures = fetch_external_reviews()
    data_frames = [airline]
    if not movie_reviews.empty:
        data_frames.append(movie_reviews)
    if not external_reviews.empty:
        data_frames.append(external_reviews)

    full = pd.concat(data_frames, ignore_index=True)
    full["text"] = full["text"].map(clean_text)
    full = full[full["text"].str.len() > 0].reset_index(drop=True)
    full = _cap_source_classes(full)
    training, test = _joint_stratified_split(full, test_size=0.2, random_state=RANDOM_STATE)
    fit, validation = _joint_stratified_split(
        training, test_size=VALIDATION_SIZE, random_state=RANDOM_STATE + 1)
    folds = _joint_stratified_folds(fit, n_splits=5)

    chosen_name, best_hyperparameters, comparison = _compare_and_tune_models(fit, folds)
    selection_model = build_pipeline(chosen_name, best_hyperparameters)
    selection_model.fit(fit["text"], fit["label"])
    validation_probabilities = selection_model.predict_proba(validation["text"])
    classes = [str(label) for label in selection_model.classes_]
    vader = load_vader_analyzer()
    if vader is None:
        neutral_gate = {"enabled": False, "reason": "VADER lexicon unavailable."}
        validation_gate_metrics = {
            "without_gate": _score_predictions(
                validation["label"].tolist(),
                _raw_predictions(validation_probabilities, classes)),
            "with_gate": _score_predictions(
                validation["label"].tolist(),
                _raw_predictions(validation_probabilities, classes)),
        }
    else:
        neutral_gate, validation_gate_metrics = _tune_neutral_gate(
            validation, validation_probabilities, classes, vader)

    final_model = build_pipeline(chosen_name, best_hyperparameters)
    final_model.fit(training["text"], training["label"])
    test_probabilities = final_model.predict_proba(test["text"])
    final_classes = [str(label) for label in final_model.classes_]
    without_gate_predictions = _raw_predictions(test_probabilities, final_classes)
    if neutral_gate.get("enabled") and vader is not None:
        with_gate_predictions, _ = _predictions_with_gate(
            test["text"].tolist(), test_probabilities, final_classes, vader, neutral_gate)
    else:
        with_gate_predictions = without_gate_predictions
    test_without = _evaluation_bundle(test, without_gate_predictions)
    test_with = _evaluation_bundle(test, with_gate_predictions)

    datasets = _dataset_metadata(full, training, test)
    metrics = {
        "labels": LABELS,
        "model": {
            "name": chosen_name,
            "best_hyperparameters": best_hyperparameters,
        },
        "model_comparison": comparison,
        "neutral_gate": neutral_gate,
        "validation_gate_metrics": validation_gate_metrics,
        "training_datasets": datasets,
        "download_failures": download_failures,
        "training_samples": int(len(training)),
        "test_samples": int(len(test)),
        "test": {
            "without_gate": test_without,
            "with_gate": test_with,
        },
        "accuracy": test_with["overall"]["accuracy"],
        "macro_f1": test_with["overall"]["macro_f1"],
    }
    artifact = {
        "format_version": 2,
        "model": final_model,
        "neutral_gate": neutral_gate,
    }
    joblib.dump(artifact, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return final_model, _report_text(
        comparison, chosen_name, best_hyperparameters, neutral_gate,
        test_without, test_with)


def _format_prediction(probabilities, classes: List[str]) -> Dict[str, Any]:
    """Return model probabilities as percentages for the three displayed labels."""
    raw_by_label = {
        str(label): float(probability)
        for label, probability in zip(classes, probabilities)
    }
    label = max(raw_by_label, key=raw_by_label.get)
    confidence = raw_by_label[label]
    return {
        "label": label,
        "confidence": round(confidence * 100, 1),
        "probabilities": {
            name: round(raw_by_label.get(name, 0.0) * 100, 1)
            for name in LABELS
        },
        "low_confidence": bool(confidence < LOW_CONFIDENCE_THRESHOLD),
    }


class SentimentClassifier:
    """Load a compatible model and apply its optional tuned neutral gate."""

    def __init__(self, path: pathlib.Path = MODEL_PATH) -> None:
        """Load the artifact, retraining transparently when it is incompatible."""
        try:
            self._load_artifact(path)
        except Exception as exc:
            print(f"No usable saved model ({type(exc).__name__}); training a new one ...")
            _, report = train_and_save()
            print(report)
            self._load_artifact(path)

    def _load_artifact(self, path: pathlib.Path) -> None:
        """Validate the saved estimator and initialize its configured VADER gate."""
        artifact = joblib.load(path)
        if not isinstance(artifact, dict) or artifact.get("format_version") != 2:
            raise ValueError("Saved model predates the source-aware model format")
        model = artifact.get("model")
        classes = [str(label) for label in getattr(model, "classes_", [])]
        if (not callable(getattr(model, "predict_proba", None))
                or set(classes) != set(LABELS)):
            raise ValueError("Saved estimator does not support all class probabilities")
        gate = artifact.get("neutral_gate", {"enabled": False})
        if not isinstance(gate, dict) or "enabled" not in gate:
            raise ValueError("Saved neutral-gate configuration is invalid")
        self.model = model
        self.neutral_gate = gate
        self.vader = load_vader_analyzer() if gate.get("enabled") else None
        if gate.get("enabled") and self.vader is None:
            self.neutral_gate = {
                "enabled": False,
                "reason": "VADER lexicon unavailable at prediction time.",
            }

    def _result(self, text: str, probabilities) -> Dict[str, Any]:
        """Format one probability row and apply the optional neutral override."""
        classes: List[str] = [str(label) for label in self.model.classes_]
        result = _format_prediction(probabilities, classes)
        result["neutral_reason"] = None
        if self.neutral_gate.get("enabled") and self.vader is not None:
            should_gate = _gate_mask(
                [text],
                np.asarray([probabilities]),
                classes,
                self.vader,
                float(self.neutral_gate["t_vader"]),
                float(self.neutral_gate["tau"]),
            )[0]
            if should_gate:
                result.update({
                    "label": "neutral",
                    "confidence": 100.0,
                    "probabilities": {
                        "negative": 0.0,
                        "neutral": 100.0,
                        "positive": 0.0,
                    },
                    "low_confidence": False,
                    "neutral_reason": "No opinion words detected",
                })
        return result

    def predict(self, review: str) -> Dict[str, Any]:
        """Validate and classify one review with confidence and gate explanation."""
        if not isinstance(review, str):
            raise ValueError("Please enter a non-empty review.")
        if len(review) > MAX_CHARS:
            raise ValueError(f"Review too long (max {MAX_CHARS} characters).")
        cleaned = clean_text(review)
        if not cleaned:
            raise ValueError("Please enter a non-empty review.")
        if len(review.strip()) < 3:
            raise ValueError("Review must be at least 3 characters long.")
        probabilities = self.model.predict_proba([cleaned])[0]
        return self._result(cleaned, probabilities)

    def predict_many(self, reviews: List[str]) -> List[str]:
        """Return one sentiment per CSV row; blank cells remain marked 'n/a'."""
        cleaned = [
            clean_text(review[:MAX_CHARS]) if isinstance(review, str) else ""
            for review in reviews
        ]
        labels = ["n/a"] * len(cleaned)
        valid = [index for index, text in enumerate(cleaned) if text]
        if valid:
            probabilities = self.model.predict_proba([cleaned[index] for index in valid])
            labels_for_valid = [
                self._result(cleaned[index], row)["label"]
                for index, row in zip(valid, probabilities)
            ]
            for index, label in zip(valid, labels_for_valid):
                labels[index] = label
        return labels

    def predict_many_with_confidence(self, reviews: List[str]) -> List[Dict[str, Any]]:
        """Return confidence-aware predictions for each non-empty review row."""
        cleaned = []
        for review in reviews:
            if isinstance(review, str):
                text = clean_text(review[:MAX_CHARS])
                if text:
                    cleaned.append(text)
        if not cleaned:
            return []
        probabilities = self.model.predict_proba(cleaned)
        return [
            self._result(text, row)
            for text, row in zip(cleaned, probabilities)
        ]
