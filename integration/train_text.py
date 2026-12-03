"""Train report classifiers on the released study split and check the exported model."""

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve

from .text_model import MODEL, ROOT, features, load_text_model, predict_report


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def validation_cutoff(y, scores):
    # Only use an unquoted ML hint where validation contained enough positive evidence.
    if y.sum() < 5:
        return np.inf
    precision, recall, thresholds = precision_recall_curve(y, scores)
    precision, recall = precision[:-1], recall[:-1]
    eligible = (precision >= 0.70) & (recall >= 0.20) & (recall * y.sum() >= 5 - 1e-8)
    if not eligible.any():
        return np.inf
    f_half = 1.25 * precision * recall / np.maximum(0.25 * precision + recall, 1e-12)
    return thresholds[np.argmax(np.where(eligible, f_half, -1.0))]


def main():
    records = read(ROOT / "radiology_ready_dataset.csv")
    by_uid = {row["uid"]: row for row in records}
    labels = [key for key in records[0] if key.startswith("lbl_")]
    if len(labels) != 25 or len(records) != len(by_uid):
        raise ValueError("Expected 25 labels and unique study identifiers")
    split_ids = {
        name: [r["uid"] for r in read(ROOT / f"outputs/report_model/data/{name}.csv")]
        for name in ("train", "val", "test")
    }
    all_ids = [uid for ids in split_ids.values() for uid in ids]
    if len(set(all_ids)) != len(all_ids) or set(all_ids) != by_uid.keys():
        raise ValueError("Mismatch or overlap between released partitions")
    reports = {
        name: [by_uid[uid]["findings_target"] + "\n" + by_uid[uid]["impression_target"] for uid in ids]
        for name, ids in split_ids.items()
    }
    targets = {
        name: np.array([[int(by_uid[uid][key]) for key in labels] for uid in ids])
        for name, ids in split_ids.items()
    }
    vectorizer = TfidfVectorizer(analyzer=features, min_df=2, sublinear_tf=True)
    train_x = vectorizer.fit_transform(reports["train"])
    val_x = vectorizer.transform(reports["val"])
    weights, biases, cutoffs = [], [], []
    for i in range(len(labels)):
        classifier = LogisticRegression(C=4, solver="liblinear", class_weight="balanced", random_state=42)
        classifier.fit(train_x, targets["train"][:, i])
        scores = classifier.predict_proba(val_x)[:, 1]
        cutoffs.append(validation_cutoff(targets["val"][:, i], scores))
        weights.append(classifier.coef_[0])
        biases.append(classifier.intercept_[0])

    MODEL.parent.mkdir(exist_ok=True, parents=True)
    temporary = MODEL.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, labels=np.array(labels), terms=vectorizer.get_feature_names_out().astype(str),
                        idf=vectorizer.idf_, weights=np.array(weights), bias=np.array(biases), cutoffs=cutoffs)
    temporary.replace(MODEL)
    model = load_text_model()
    test_x = vectorizer.transform(reports["test"])
    test_scores = 1.0 / (1.0 + np.exp(-(test_x @ np.array(weights).T + np.array(biases))))
    # Exercise the deployed implementation for every study against the training library.
    for text, expected in zip(reports["test"], test_scores, strict=True):
        result = predict_report(text, model)
        np.testing.assert_allclose([result[k]["score"] for k in labels], expected, atol=1e-8)
    decisions = test_scores >= np.array(cutoffs)
    per_label = {}
    for i, key in enumerate(labels):
        positives = targets["test"][:, i].astype(bool)
        selected = decisions[:, i]
        tp = int((selected & positives).sum())
        per_label[key] = {
            "train_positives": int(targets["train"][:, i].sum()),
            "validation_positives": int(targets["val"][:, i].sum()),
            "test_positives": int(positives.sum()), "test_flagged": int(selected.sum()),
            "cutoff": float(cutoffs[i]) if np.isfinite(cutoffs[i]) else None,
            "test_precision": tp / int(selected.sum()) if selected.any() else None,
            "test_recall": tp / int(positives.sum()) if positives.any() else None,
            "test_average_precision": float(average_precision_score(positives, test_scores[:, i])),
        }
    metrics = {
        "target": "Presence of each supplied CSV label, not independently adjudicated report evidence.",
        "split_sizes": {name: len(ids) for name, ids in split_ids.items()},
        "text_hint_labels_enabled": int(np.isfinite(cutoffs).sum()),
        "test_macro_average_precision": float(average_precision_score(targets["test"], test_scores, average="macro")),
        "test_micro_average_precision": float(average_precision_score(targets["test"], test_scores, average="micro")),
        "labels": per_label,
    }
    (MODEL.parent / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in metrics.items() if key != "labels"}, indent=2))


if __name__ == "__main__":
    main()
