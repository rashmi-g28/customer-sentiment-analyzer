"""Train the model and save its report: python train.py."""
from sentiment_core import METRICS_PATH, MODEL_PATH, train_and_save

_, report = train_and_save()
print(report)
print("Saved model to", MODEL_PATH)
print("Saved metrics to", METRICS_PATH)
