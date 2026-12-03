"""Inference for the 25-label English report classifier; scores are uncalibrated."""

import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "outputs/integration/text/model.npz"
WORDS = re.compile(r"[a-z]+[a-z0-9]*")


def features(text):
    words = WORDS.findall(text.lower())
    return words + [f"{a} {b}" for a, b in zip(words, words[1:])]


@lru_cache(maxsize=1)
def load_text_model(path=MODEL):
    with np.load(path, allow_pickle=False) as arrays:
        model = {key: arrays[key] for key in arrays.files}
    model["vocabulary"] = {str(term): i for i, term in enumerate(model.pop("terms"))}
    return model


def predict_report(text, model=None):
    model = load_text_model() if model is None else model
    vocabulary = model["vocabulary"]
    counts = Counter(vocabulary[term] for term in features(text) if term in vocabulary)
    if not counts:
        return {str(key): {"score": None, "flagged": False} for key in model["labels"]}
    columns = list(counts)
    weights = (1.0 + np.log(list(counts.values()))) * model["idf"][columns]
    logits = model["weights"][:, columns] @ (weights / np.linalg.norm(weights)) + model["bias"]
    scores = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))
    return {
        str(label): {"score": float(score), "flagged": bool(score >= cutoff)}
        for label, score, cutoff in zip(model["labels"], scores, model["cutoffs"], strict=True)
    }
