"""Compare available impression predictions on the same studies and references."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from baseline import normalize, read_studies, rouge_l_f1


ROOT = Path(__file__).resolve().parents[1] / "outputs" / "report_model"


def read_predictions(path, references):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    predictions = {}
    for row in rows:
        uid = row["uid"]
        if uid in predictions or uid not in references:
            raise ValueError(f"Unexpected or duplicate study {uid} in {path}")
        if any(row[key] != references[uid][key] for key in ("findings_target", "impression_target")):
            raise ValueError(f"Study {uid} in {path} differs from the split manifest")
        predictions[uid] = row["prediction"]
    if predictions.keys() != references.keys():
        raise ValueError(f"Incomplete prediction set in {path}")
    return predictions


def summarize(predictions, references, subset):
    if not subset:
        return {"studies": 0}
    gold = [(predictions[uid], references[uid]["impression_target"]) for uid in subset]
    return {
        "studies": len(gold),
        "mean_rouge_l_f1": sum(rouge_l_f1(pred, ref) for pred, ref in gold) / len(gold),
        "exact_match": sum(normalize(pred) == normalize(ref) for pred, ref in gold) / len(gold),
    }


def write_review(path, references, seen, models):
    fields = ["uid", "findings_target", "impression_target", *models, "seen_findings_in_train"]
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for uid, row in references.items():
            writer.writerow({
                **row,
                **{name: predictions[uid] for name, predictions in models.items()},
                "seen_findings_in_train": normalize(row["findings_target"]) in seen,
            })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    train = read_studies(args.root / "data" / "train.csv")
    rows = read_studies(args.root / "data" / f"{args.split}.csv")
    references = {row["uid"]: row for row in rows}
    if any(row["uid"] in references for row in train):
        raise ValueError("Evaluation studies overlap with training")
    seen = {normalize(row["findings_target"]) for row in train}
    unseen_ids = [uid for uid, row in references.items() if normalize(row["findings_target"]) not in seen]
    most_common = Counter(normalize(row["impression_target"]) for row in train).most_common(1)[0][0]
    models = {}
    for name in ("baseline", "seq2seq"):
        path = args.root / name / f"{args.split}_predictions.csv"
        if path.is_file():
            models[name] = read_predictions(path, references)
    if not models:
        raise ValueError(f"No model predictions found for the {args.split} split")
    candidates = {"most_common_train_impression": dict.fromkeys(references, most_common), **models}
    report = {
        name: {
            "all": summarize(predictions, references, references.keys()),
            "unseen_findings": summarize(predictions, references, unseen_ids),
        }
        for name, predictions in candidates.items()
    }
    output = args.root / f"{args.split}_comparison.json"
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_review(args.root / f"{args.split}_review.csv", references, seen, models)
    print(output.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
