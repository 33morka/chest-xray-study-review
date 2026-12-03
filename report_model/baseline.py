"""Find a training report with similar findings, and return its impression."""

import argparse
import csv
import gzip
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs" / "report_model" / "data"
OUTPUT = ROOT / "outputs" / "report_model" / "baseline"
FIELDS = ("uid", "findings_target", "impression_target")
WORDS = re.compile(r"[a-z0-9]+")


def normalize(text):
    return " ".join(text.lower().split())


def terms(text):
    words = WORDS.findall(text.lower())
    return Counter(words + [a + " " + b for a, b in zip(words, words[1:])])


def read_studies(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: required columns are {', '.join(FIELDS)}")
        rows = [{field: row[field].strip() for field in FIELDS} for row in reader]
    if not rows or any(not all(row.values()) for row in rows):
        raise ValueError(f"{path}: expected nonempty studies, findings and impressions")
    if len({row["uid"] for row in rows}) != len(rows):
        raise ValueError(f"{path}: duplicate uid")
    return rows


def fit(documents):
    counts = [terms(row["findings_target"]) for row in documents]
    frequency = Counter()
    for document in counts:
        frequency.update(document.keys())
    idf = {term: 1 + math.log((1 + len(documents)) / (1 + count))
           for term, count in frequency.items()}
    postings = defaultdict(list)
    for index, document in enumerate(counts):
        weights = {term: (1 + math.log(count)) * idf[term] for term, count in document.items()}
        norm = math.sqrt(sum(weight * weight for weight in weights.values()))
        if not norm:
            raise ValueError(f"Findings for study {documents[index]['uid']} contain no word tokens")
        for term, weight in weights.items():
            postings[term].append((index, weight / norm))
    return {"version": 1, "documents": documents, "idf": idf, "postings": postings}


def retrieve(model, findings):
    weights = {term: (1 + math.log(count)) * model["idf"][term]
               for term, count in terms(findings).items() if term in model["idf"]}
    if not weights:
        return {"prediction": "", "source_uid": "", "cosine_similarity": 0.0}
    norm = math.sqrt(sum(weight * weight for weight in weights.values()))
    scores = defaultdict(float)
    for term, weight in weights.items():
        for index, source_weight in model["postings"][term]:
            scores[index] += weight / norm * source_weight
    # Ties between duplicate findings follow their order in the training manifest.
    index = max(scores, key=lambda i: (scores[i], -i))
    nearest = model["documents"][index]
    return {"prediction": nearest["impression_target"], "source_uid": nearest["uid"],
            "cosine_similarity": round(min(1.0, scores[index]), 8)}


def rouge_l_f1(prediction, reference):
    """ROUGE-L F1 from the longest common token subsequence, without stemming."""
    predicted = WORDS.findall(prediction.lower())
    expected = WORDS.findall(reference.lower())
    if not expected or not predicted:
        return 0.0
    previous = [0] * (len(expected) + 1)
    for token in predicted:
        current = [0]
        for i, target in enumerate(expected):
            current.append(previous[i] + 1 if token == target else max(previous[i + 1], current[-1]))
        previous = current
    return 2 * previous[-1] / (len(predicted) + len(expected))


def evaluate(model, studies, output, split):
    train_ids = {doc["uid"] for doc in model["documents"]}
    if any(row["uid"] in train_ids for row in studies):
        raise ValueError("Evaluation contains training study identifiers")
    seen = {normalize(doc["findings_target"]) for doc in model["documents"]}
    predictions = []
    for row in studies:
        result = retrieve(model, row["findings_target"])
        prediction = result["prediction"]
        predictions.append({
            **row, **result,
            "seen_findings_in_train": normalize(row["findings_target"]) in seen,
            "rouge_l_f1": rouge_l_f1(prediction, row["impression_target"]),
            "exact_impression_match": normalize(prediction) == normalize(row["impression_target"]),
        })
    metrics = {"split": split, "training_studies": len(train_ids)}
    groups = {
        "all": predictions,
        "unseen_findings": [r for r in predictions if not r["seen_findings_in_train"]],
        "seen_findings": [r for r in predictions if r["seen_findings_in_train"]],
    }
    for key, rows in groups.items():
        metrics[key] = {"studies": len(rows)}
        if rows:
            for metric in ("rouge_l_f1", "exact_impression_match"):
                metrics[key][metric] = sum(r[metric] for r in rows) / len(rows)
            metrics[key]["no_matching_vocabulary"] = sum(not r["source_uid"] for r in rows)
    output.mkdir(parents=True, exist_ok=True)
    with (output / f"{split}_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    (output / f"{split}_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    train = commands.add_parser("train", help="Build the index from the training manifest")
    train.add_argument("--train", type=Path, default=DATA / "train.csv")
    train.add_argument("--model", type=Path, default=OUTPUT / "model.json.gz")
    for name in ("evaluate", "predict"):
        command = commands.add_parser(name)
        command.add_argument("--model", type=Path, default=OUTPUT / "model.json.gz")
        if name == "evaluate":
            command.add_argument("--split", choices=["val", "test"], default="val")
            command.add_argument("--data-dir", type=Path, default=DATA)
            command.add_argument("--output-dir", type=Path, default=OUTPUT)
        else:
            command.add_argument("--findings", required=True, help="English findings to look up")
    args = parser.parse_args()
    if args.action == "train":
        model = fit(read_studies(args.train))
        args.model.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(args.model, "wt", encoding="utf-8", compresslevel=6) as stream:
            json.dump(model, stream, separators=(",", ":"))
        print(f"Indexed {len(model['documents'])} training studies in {args.model}")
        return
    with gzip.open(args.model, "rt", encoding="utf-8") as stream:
        model = json.load(stream)
    if model["version"] != 1:
        raise ValueError("Unsupported retrieval model version")
    if args.action == "predict":
        result = retrieve(model, args.findings)
    else:
        studies = read_studies(args.data_dir / f"{args.split}.csv")
        result = evaluate(model, studies, args.output_dir, args.split)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
