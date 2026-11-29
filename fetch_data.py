"""Download and cache real public review datasets for model training."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import pathlib
import time
import urllib.error
import urllib.request

import pandas as pd

BASE = pathlib.Path(__file__).parent
DATA_DIR = BASE / "data"
YELP_CACHE_PATH = DATA_DIR / "yelp_review_full_cache.jsonl"
TWEETEVAL_DIR = DATA_DIR / "tweeteval_sentiment"
TWEETEVAL_BASE_URL = (
    "https://raw.githubusercontent.com/cardiffnlp/tweeteval/main/datasets/sentiment"
)
TWEETEVAL_FILES = {
    "train_text.txt": f"{TWEETEVAL_BASE_URL}/train_text.txt",
    "train_labels.txt": f"{TWEETEVAL_BASE_URL}/train_labels.txt",
    "mapping.txt": f"{TWEETEVAL_BASE_URL}/mapping.txt",
}
YELP_ROWS_URL = "https://datasets-server.huggingface.co/rows"
YELP_QUERY = (
    "dataset=Yelp%2Fyelp_review_full&config=yelp_review_full"
    "&split=train&offset={offset}&length=100"
)
YELP_FETCH_ROWS = 10000
YELP_PAGE_SIZE = 100
MAX_EXTERNAL_PER_CLASS = 1500
RANDOM_STATE = 42
TWEETEVAL_LABELS = {0: "negative", 1: "neutral", 2: "positive"}


def _read_url(url: str, timeout: int = 30) -> bytes:
    """Fetch a public dataset resource with a descriptive user agent."""
    request = urllib.request.Request(
        url, headers={"User-Agent": "CustomerReviewSentimentDemo/1.0"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def _fetch_yelp_page(offset: int) -> list:
    """Fetch and validate one 100-row page from the official YelpReviewFull mirror."""
    url = f"{YELP_ROWS_URL}?{YELP_QUERY.format(offset=offset)}"
    last_error = None
    for attempt in range(2):
        try:
            response = json.loads(_read_url(url))
            rows = response.get("rows", [])
            if len(rows) != YELP_PAGE_SIZE:
                raise ValueError(f"Expected 100 Yelp rows at offset {offset}, found {len(rows)}")
            return [item["row"] for item in rows]
        except (OSError, ValueError, KeyError, urllib.error.URLError) as exc:
            last_error = exc
            if attempt == 0:
                time.sleep(0.5)
    raise RuntimeError(f"Yelp dataset page at offset {offset} failed: {last_error}")


def _download_yelp_cache() -> None:
    """Cache a bounded sample of real Yelp training rows as unchanged JSON records."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    offsets = range(0, YELP_FETCH_ROWS, YELP_PAGE_SIZE)
    with ThreadPoolExecutor(max_workers=10) as executor:
        pages = list(executor.map(_fetch_yelp_page, offsets))
    cache_tmp = YELP_CACHE_PATH.with_suffix(".jsonl.tmp")
    try:
        with cache_tmp.open("w", encoding="utf-8", newline="\n") as cache_file:
            for page in pages:
                for row in page:
                    cache_file.write(json.dumps(row, ensure_ascii=False) + "\n")
        cache_tmp.replace(YELP_CACHE_PATH)
    finally:
        if cache_tmp.exists():
            cache_tmp.unlink()


def _balanced_sample(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    """Take a deterministic equal-sized sample per published sentiment label."""
    if frame.empty:
        raise ValueError(f"{source} contained no usable review rows")
    counts = frame["label"].value_counts()
    if not all(label in counts.index for label in ("negative", "neutral", "positive")):
        raise ValueError(f"{source} did not contain all three sentiment labels")
    sample_count = min(MAX_EXTERNAL_PER_CLASS, *(int(counts[label]) for label in counts.index))
    if sample_count < 1:
        raise ValueError(f"{source} did not contain samples for every sentiment")
    samples = [
        group.sample(n=sample_count, random_state=RANDOM_STATE)
        for _, group in frame.groupby("label", sort=True)
    ]
    sampled = pd.concat(samples, ignore_index=True)
    sampled["source"] = source
    return sampled[["text", "label", "source"]]


def _load_yelp_reviews() -> pd.DataFrame:
    """Load real Yelp 1-5 star reviews and map ratings to three sentiment labels."""
    if not YELP_CACHE_PATH.exists():
        _download_yelp_cache()
    records = [
        json.loads(line)
        for line in YELP_CACHE_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    raw = pd.DataFrame(records)
    if not {"text", "label"}.issubset(raw.columns):
        raise ValueError("Cached Yelp data is missing the published text/label fields")
    star_labels = pd.to_numeric(raw["label"], errors="coerce")
    labels = star_labels.map({
        0: "negative", 1: "negative", 2: "neutral",
        3: "positive", 4: "positive",
    })
    reviews = pd.DataFrame({"text": raw["text"], "label": labels})
    reviews = reviews.dropna(subset=["text", "label"])
    reviews["text"] = reviews["text"].astype(str)
    return _balanced_sample(reviews, "yelp_review_full")


def _download_tweeteval_file(filename: str, url: str) -> pathlib.Path:
    """Download one verified raw TweetEval file only when its cache is absent."""
    TWEETEVAL_DIR.mkdir(parents=True, exist_ok=True)
    destination = TWEETEVAL_DIR / filename
    if not destination.exists():
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        try:
            temporary.write_bytes(_read_url(url))
            temporary.replace(destination)
        finally:
            if temporary.exists():
                temporary.unlink()
    return destination


def _load_tweeteval_reviews() -> pd.DataFrame:
    """Load TweetEval's published training split and apply its official label map."""
    paths = {
        name: _download_tweeteval_file(name, url)
        for name, url in TWEETEVAL_FILES.items()
    }
    mapping = {}
    for line in paths["mapping.txt"].read_text(encoding="utf-8").splitlines():
        code, label = line.split("\t", 1)
        mapping[int(code)] = label.strip()
    if mapping != TWEETEVAL_LABELS:
        raise ValueError(f"TweetEval label mapping differed from expected official mapping: {mapping}")

    texts = paths["train_text.txt"].read_text(encoding="utf-8").splitlines()
    codes = paths["train_labels.txt"].read_text(encoding="utf-8").splitlines()
    if len(texts) != len(codes):
        raise ValueError("TweetEval text and label files have different row counts")
    reviews = pd.DataFrame({
        "text": texts,
        "label": [mapping[int(code)] for code in codes],
    })
    return _balanced_sample(reviews, "tweeteval_sentiment")


def fetch_external_reviews() -> tuple[pd.DataFrame, list[str]]:
    """Try Yelp Review Full first, fall back to TweetEval, and report failures."""
    failures = []
    try:
        reviews = _load_yelp_reviews()
        print(f"Using Yelp Review Full: {len(reviews)} balanced training reviews cached under data/.")
        return reviews, failures
    except Exception as exc:
        failures.append(f"Yelp Review Full: {type(exc).__name__}: {exc}")
        print(f"Yelp Review Full download/load failed ({type(exc).__name__}: {exc}); trying TweetEval.")

    try:
        reviews = _load_tweeteval_reviews()
        print(f"Using TweetEval sentiment: {len(reviews)} balanced training tweets cached under data/.")
        return reviews, failures
    except Exception as exc:
        failures.append(f"TweetEval sentiment: {type(exc).__name__}: {exc}")
        print(
            f"TweetEval download/load failed ({type(exc).__name__}: {exc}); "
            "continuing with the existing airline and movie datasets only."
        )
    return pd.DataFrame(columns=["text", "label", "source"]), failures


if __name__ == "__main__":
    from sentiment_core import ensure_data

    ensure_data()
    frame, failures = fetch_external_reviews()
    if frame.empty:
        print("No additional public review dataset was available.")
    else:
        print(frame.groupby(["source", "label"]).size().to_string())
    if failures:
        print("Download attempts that failed:")
        for failure in failures:
            print(f"- {failure}")
