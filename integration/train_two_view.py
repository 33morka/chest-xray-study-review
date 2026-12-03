"""Compare frontal and paired-view image-to-report retrieval on matched studies."""

import argparse
import csv
import io
import json
import math
import zipfile
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F

from report_model.baseline import terms

from .train_vision import features_for, read_data
from .vision import OUTPUT, ROOT, load_encoder, reference_distance


EXPERIMENT = ROOT / "outputs/integration/two_view"
SPLITS = ("train", "val", "test")


def read_pairs(bundle):
    _, splits = read_data(ROOT / "radiology_ready_dataset.csv", ROOT / "outputs/report_model/data")
    with bundle.open("reports_curated.csv") as source:
        reader = csv.DictReader(io.TextIOWrapper(source, encoding="utf-8-sig", newline=""))
        reports = {row["uid"]: row for row in reader}
    pairs = {}
    for split, rows in splits.items():
        pairs[split] = []
        for row in rows:
            report = reports[row["uid"]]
            if report["split"] != split or any(report[key] != row[key] for key in ("frontal_img", "lateral_img")):
                raise ValueError(f"Archived study does not match recorded pair: {row['uid']}")
            if row["lateral_img"]:
                pairs[split].append({**row, "text": report["findings_raw"] + "\n" + report["impression_raw"]})
    return pairs


def text_matrix(pairs):
    counts = {split: [terms(row["text"]) for row in pairs[split]] for split in SPLITS}
    df = Counter(term for document in counts["train"] for term in document)
    vocabulary = {term: index for index, (term, _) in enumerate(df.most_common(2048))}
    total = len(pairs["train"])
    idf = {term: 1 + math.log((1 + total) / (1 + df[term])) for term in vocabulary}
    matrices = {}
    for split, docs in counts.items():
        vectors = torch.zeros((len(docs), len(vocabulary)))
        for row, document in enumerate(docs):
            for term, count in document.items():
                if term in vocabulary:
                    vectors[row, vocabulary[term]] = (1 + math.log(count)) * idf[term]
        matrices[split] = F.normalize(vectors)
    return matrices, vocabulary, idf


def project(features, state):
    transformed = (features - state["center"]) / state["scale"] @ state["basis"]
    return F.normalize(transformed / state["projection_scale"] @ state["weights"] + state["intercept"])


def fit(views, texts, path):
    train = views["train"]
    center = train.mean(0)
    scale = train.std(0).clamp_min(0.01)
    normalized = (train - center) / scale
    _, _, basis = torch.pca_lowrank(normalized, q=128, center=False)
    design = normalized @ basis
    projection_scale = design.std(0).clamp_min(0.01)
    design = design / projection_scale
    intercept = texts["train"].mean(0)
    ridge = design.T @ design + 200 * torch.eye(design.shape[1])
    weights = torch.linalg.solve(ridge, design.T @ (texts["train"] - intercept))
    state = {"center": center, "scale": scale, "basis": basis, "projection_scale": projection_scale,
             "weights": weights, "intercept": intercept}
    torch.save(state, path)
    return {split: project(views[split], state) for split in SPLITS[1:]}


def evaluate(representations, texts, pairs, name):
    metrics = {}
    for split, predicted in representations.items():
        # Rank only reports from this evaluation split. Access to these texts is for scoring only.
        scores = predicted @ texts[split].T
        true_scores = scores.diag()
        # Average rank over any exact score tie, including frequently repeated templates.
        ranks = (scores > true_scores[:, None]).sum(1) + 0.5 * (scores == true_scores[:, None]).sum(1) + 0.5
        retrieved = (predicted @ texts["train"].T).argmax(1)
        nearest = (texts["train"][retrieved] * texts[split]).sum(1)
        metrics[split] = {
            "studies": len(ranks), "mean_reciprocal_rank": float((1 / ranks).mean()),
            "paired_report_top_10_rate": float((ranks <= 10).float().mean()),
            "mean_retrieved_train_report_similarity": float(nearest.mean()),
        }
        with (EXPERIMENT / f"{split}_{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["uid", "paired_report_rank", "retrieved_train_uid", "tfidf_similarity"])
            for row, rank, index, overlap in zip(pairs[split], ranks.tolist(), retrieved.tolist(), nearest.tolist()):
                writer.writerow([row["uid"], rank, pairs["train"][index]["uid"], overlap])
    return metrics


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive", type=Path, default=Path.home() / "Desktop/depi/iu_xray_curated (3).zip")
    args = cli.parse_args()
    torch.set_num_threads(6)
    EXPERIMENT.mkdir(exist_ok=True, parents=True)
    encoder = load_encoder(OUTPUT)
    frontal, lateral = {}, {}
    with zipfile.ZipFile(args.archive) as bundle:
        pairs = read_pairs(bundle)
        for split, rows in pairs.items():
            frontal[split] = features_for(bundle, rows, encoder, EXPERIMENT, split + "_frontal", 24)
            side = [{**row, "frontal_img": row["lateral_img"]} for row in rows]
            lateral[split] = features_for(bundle, side, encoder, EXPERIMENT, split + "_lateral", 24)
    texts, vocabulary, idf = text_matrix(pairs)
    metrics = {"target": "Full original Findings and Impression encoded with train-only TF-IDF",
               "encoder": "Frozen ImageNet ResNet-18", "clinical_accuracy_measured": False}
    two = {split: torch.cat((frontal[split], lateral[split]), dim=1) for split in SPLITS}
    for name, features in (("frontal", frontal), ("both", two)):
        torch.manual_seed(42)
        predictions = fit(features, texts, EXPERIMENT / f"{name}.pt")
        metrics[name] = evaluate(predictions, texts, pairs, name)
    report_alignment = (predictions["val"] * texts["val"]).sum(1)
    screen = {}
    for name, views in (("frontal", frontal), ("lateral", lateral)):
        references = F.normalize(views["train"])
        screen[name] = {"references": references,
                        "cutoff": float(torch.quantile(reference_distance(views["val"], references), 0.97))}
    temporary = EXPERIMENT / "runtime.tmp"
    torch.save({"vocabulary": vocabulary, "idf": idf, "screen": screen,
                "low_alignment": float(torch.quantile(report_alignment, 0.10))}, temporary)
    temporary.replace(EXPERIMENT / "runtime.pt")
    (EXPERIMENT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
