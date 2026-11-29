# Customer Review Sentiment Demo

A Flask application that classifies customer reviews as positive, negative, or
neutral. It combines public review datasets, word/character TF-IDF features,
cross-validated classifier selection, and an optional validation-tuned VADER
neutral gate.

## Features

- Single-review results with confidence, probabilities for all three classes,
  class-colored progress bars, and a warning below 55% confidence.
- Product-style examples, review validation, and friendly error pages.
- CSV batch analysis with a 5,000-row cap, empty-row notices, sentiment summary
  cards, Chart.js charts, client-side search/filtering, and CSV export.
- A Model Metrics page with classifier comparison, test-set scores by class and
  dataset source, and a shaded confusion matrix.
- Automatic model retraining if `model.joblib` is missing, incompatible, or
  cannot provide class probabilities.

## Project structure

```text
app.py                  Flask routes and request validation
sentiment_core.py       Cleaning, training, metrics, and prediction
train.py                Trains the model and writes metrics.json
fetch_data.py           Downloads and caches public review data
templates/
  index.html            Review form and CSV dashboard
  metrics.html          Model performance page
  error.html            Friendly HTTP error page
static/
  style.css             Responsive application styles
data/                   Cached datasets, VADER lexicon, and model-selection features
model.joblib            Trained probability-capable classifier
metrics.json            Held-out evaluation results
sample.csv              Example batch upload
requirements.txt        Python dependencies
```

## Run

Run these commands from `customer-sentiment-analyzer`, using the same Python
interpreter for installation, training, and the app:

```text
python -m pip install -r requirements.txt
python train.py
python app.py
```

On Windows, if `python` resolves to the wrong interpreter, use its full path for
all three commands, for example:

```text
C:\Python313\python.exe -m pip install -r requirements.txt
C:\Python313\python.exe train.py
C:\Python313\python.exe app.py
```

Open <http://127.0.0.1:5000>. Do not open the template files directly. The first
training run downloads the existing airline/movie datasets and attempts the
additional public-data sources described below. Downloads are cached under
`data/`.

## Using the pages

### Home

Enter a review of 3-5,000 characters or select a sample, then choose **Analyze**.
For batch analysis, upload a `.csv` with a review-like header such as `review`,
`text`, `comment`, or `feedback`. The dashboard reports sentiment counts and
confidence, supports filtering and searching, and downloads `review`,
`sentiment`, and `confidence` columns. Empty review cells are skipped, and only
the first 5,000 rows are processed. `sample.csv` is ready to try.

### Model Metrics

Visit <http://127.0.0.1:5000/metrics> to view the selected classifier and
hyperparameters, training-only model comparison, held-out test results, per-
source scores, gate results, and confusion matrix. If metrics are absent, run
`python train.py` to generate both `model.joblib` and `metrics.json`.

## Datasets and labels

The training pipeline retains up to 500 examples for each
source/sentiment-label combination, sampled deterministically. Each source
keeps its own identifier for source-stratified training/test splits and
per-source reporting.

| Dataset | Public source | Label derivation | Rows used in this run |
|---|---|---|---:|
| Twitter US Airline Sentiment | [GitHub dataset](https://github.com/richardcsuwandi/airline-sentiment) | Published positive, neutral, and negative labels | 1,500 |
| NLTK `movie_reviews` | [NLTK data package](https://github.com/nltk/nltk_data/tree/gh-pages/packages/corpora) | Published positive/negative corpus folders | 1,000 |
| Yelp Review Full | [Hugging Face dataset](https://huggingface.co/datasets/Yelp/yelp_review_full) | Dataset labels 0-4 represent 1-5 stars: 1-2 negative, 3 neutral, 4-5 positive | 1,500 |
| TweetEval sentiment (fallback) | [CardiffNLP repository](https://github.com/cardiffnlp/tweeteval/tree/main/datasets/sentiment) | Official mapping: 0 negative, 1 neutral, 2 positive | Not used |

Yelp Review Full is attempted first. If it cannot be downloaded or loaded, the
official TweetEval training files are attempted. If both fail, training
continues with the airline and movie-review datasets; failures are recorded in
`metrics.json` and displayed on the metrics page. Only the source that succeeds
is included alongside the existing datasets.

## Cleaning and model selection

One shared cleaner is used for training and prediction. It lowercases text,
removes URLs and @mentions, removes the `#` symbol while retaining the hashtag
word, reduces repeated characters, normalizes whitespace, preserves emoji, and
prefixes up to three words after `not`, `no`, `never`, or `n't` with `NOT_`.
There is no stop-word removal.

The feature pipeline combines word TF-IDF (`ngram_range=(1, 2)`,
`sublinear_tf=True`, `min_df=2`) and character-boundary TF-IDF
(`analyzer="char_wb"`, `ngram_range=(2, 5)`, `sublinear_tf=True`, `min_df=3`).
LogisticRegression (`class_weight="balanced"`, `max_iter=3000`) and LinearSVC
(`class_weight="balanced"`, `max_iter=5000`) use balanced class weights;
LinearSVC is calibrated so every selected model supports `predict_proba`.
LogisticRegression, calibrated LinearSVC, and ComplementNB are compared using
five-fold source/label-stratified cross-validation on training data. A small
grid search tunes the top baseline CV candidate. The held-out test split is not
used for model or gate selection.

VADER's published NLTK lexicon is downloaded to `data/` when needed. A neutral
gate is selected only on a validation split from the training data: it can
override a prediction only when VADER's compound score is within the selected
low-opinion threshold and the model's positive/negative probability is below
the selected threshold. Gate settings must improve validation macro F1 while
limiting accuracy and positive/negative recall losses to at most two percentage
points. If no qualifying setting improves macro F1, or VADER is unavailable,
the gate is disabled. A fired gate returns a neutral result with the reason
"No opinion words detected."

## Measured results

This run used **3,200 training rows** and **800 held-out test rows** after
source/label-stratified splitting. Yelp Review Full downloaded successfully, so
TweetEval was not needed. No dataset download failed.

The selected model is **LogisticRegression (`C=10.0`)**. Five-fold CV comparison
(macro F1 and accuracy):

| Candidate | CV macro F1 | CV accuracy |
|---|---:|---:|
| LogisticRegression (selected) | 0.7068 | 0.7203 |
| Calibrated LinearSVC | 0.7022 | 0.7156 |
| ComplementNB | 0.5364 | 0.6391 |

With the validation-selected neutral gate (`t_vader=0.0`, `tau=0.5`), held-out
test accuracy is **74.25%** and macro F1 is **72.96%**. The previous model's
80.4% accuracy / 75.02% macro F1 is higher; the new mixed-source benchmark
includes product reviews and should not be compared as if it were the same test
set.

| Overall class (with gate) | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Negative | 77.05% | 78.33% | 77.69% | 300 |
| Neutral | 62.81% | 62.50% | 62.66% | 200 |
| Positive | 79.05% | 78.00% | 78.52% | 300 |

| Test source | Samples | Accuracy | Macro F1 | Neutral recall |
|---|---:|---:|---:|---:|
| Twitter US Airline Sentiment | 300 | 77.33% | 77.42% | 78.00% |
| NLTK `movie_reviews` | 200 | 82.00% | 81.98% | N/A (no neutral labels) |
| Yelp Review Full | 300 | 66.00% | 65.53% | 47.00% |

Per-source macro F1 averages only the classes present in that source.

Overall neutral F1 improved from **61.27% without the gate** to **62.66% with
the gate** on this held-out test set. The gate increased overall accuracy from
73.75% to 74.25% and macro F1 from 72.32% to 72.96%. Full per-class metrics,
confusion matrices, validation results, and both gated/ungated per-source
scores are in `metrics.json` and on the Model Metrics page.

## Known limitations

Neutral labels from 3-star reviews and neutral tweets are subjective, and
neutral remains the most difficult class overall (especially in the Yelp test
subset). The gate only catches opinion-free text; it cannot resolve mixed or
weakly expressed opinions. Domain and platform differences remain, so results
may be less accurate outside the datasets represented in training. Confidence
values are model probability estimates, not guarantees.

## Ideas for future work

- Evaluate with additional real product/business review sources and a
  source-held-out benchmark.
- Improve probability calibration without selecting on the test data.
- Add multilingual datasets and language-aware cleaning.
