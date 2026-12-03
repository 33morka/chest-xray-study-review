"""Train and evaluate the frontal radiograph classifier on the released study split."""

import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

if __package__:
    from .vision import ROOT, OUTPUT, WEIGHTS_SHA256, encode, image_tensor, load_encoder, scores_from_features
else:
    from vision import ROOT, OUTPUT, WEIGHTS_SHA256, encode, image_tensor, load_encoder, scores_from_features


def read_data(csv_path, split_dir):
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        labels = [key for key in reader.fieldnames if key.startswith("lbl_")]
        rows = list(reader)
    if len(labels) != 25:
        raise ValueError(f"Expected 25 labels; found {len(labels)}")
    studies = {row["uid"]: row for row in rows}
    if len(studies) != len(rows):
        raise ValueError("Nonunique radiology study UID")
    split_rows = {}
    seen = set()
    for split in ("train", "val", "test"):
        with (split_dir / f"{split}.csv").open(encoding="utf-8-sig", newline="") as stream:
            ids = [r["uid"] for r in csv.DictReader(stream)]
        if not ids or seen.intersection(ids) or len(ids) != len(set(ids)):
            raise ValueError(f"Invalid or overlapping {split} split")
        split_rows[split] = [studies[uid] for uid in ids]
        seen.update(ids)
    if seen != studies.keys():
        raise ValueError("Study list and splits differ")
    return labels, split_rows


def features_for(zip_file, rows, encoder, directory, split, batch_size):
    members = [zip_file.getinfo("images_384/" + row["frontal_img"]) for row in rows]
    # Include the encoder, preprocessing, study order and image identity in the cache key.
    signature = hashlib.sha256(WEIGHTS_SHA256.encode())
    signature.update((Path(__file__).with_name("vision.py")).read_bytes())
    for row, member in zip(rows, members, strict=True):
        signature.update(f"{row['uid']}\0{member.filename}\0{member.CRC}\n".encode())
    key = signature.hexdigest()
    cache = directory / f"{split}_features.npz"
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as data:
            if str(data["signature"]) == key:
                return torch.from_numpy(data["features"])
    batches = []
    for offset in range(0, len(members), batch_size):
        group = members[offset:offset + batch_size]
        inputs = torch.stack([image_tensor(zip_file.read(member)) for member in group])
        batches.append(encode(encoder, inputs))
        done = offset + len(group)
        if offset == 0 or done == len(members) or (offset // batch_size + 1) % 20 == 0:
            print(f"Encoded {split}: {done}/{len(members)}", flush=True)
    features = torch.cat(batches)
    temporary = cache.with_suffix(".tmp.npz")
    np.savez(temporary, features=features.numpy(), signature=key)
    temporary.replace(cache)
    return features


def precision_recall_curve(y, scores):
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    last = np.r_[np.flatnonzero(ranked[:-1] != ranked[1:]), len(ranked) - 1]
    true_pos = np.cumsum(y[order])[last]
    predicted = last + 1
    precision = true_pos / predicted
    recall = true_pos / max(1, y.sum())
    return ranked[last], true_pos, precision, recall


def average_precision(y, scores):
    _, _, precision, recall = precision_recall_curve(y, scores)
    return float(np.sum(np.diff(np.r_[0., recall]) * precision))


def operating_point(y, scores):
    thresholds, tp, precision, recall = precision_recall_curve(y, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    eligible = ((y.sum() >= 8) & (tp >= 3) & (precision >= max(.35, 1.5 * y.mean()))
                & (recall >= .15))
    enabled = bool(eligible.any())
    index = int(np.argmax(np.where(eligible, f1, -1) if enabled else f1))
    return {"threshold": float(thresholds[index]), "review_enabled": enabled,
            "positives": int(y.sum()), "precision": float(precision[index]),
            "recall": float(recall[index]), "true_positives": int(tp[index])}


def decision_metrics(y, predictions):
    tp = int(np.count_nonzero((y == 1) & predictions))
    fp = int(np.count_nonzero((y == 0) & predictions))
    fn = int(np.count_nonzero((y == 1) & ~predictions))
    return {"positives": tp + fn, "predicted": tp + fp, "true_positives": tp,
            "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn),
            "f1": 2 * tp / max(1, 2 * tp + fp + fn)}


def fit_heads(x, targets, penalty):
    weight = torch.zeros(x.shape[1], targets.shape[1], requires_grad=True)
    positives = targets.sum(0)
    negatives = len(targets) - positives
    pos_weight = (negatives / positives.clamp_min(1)).sqrt().clamp(1., 10.)
    intercept = ((positives + 0.5) * pos_weight / (negatives + 0.5)).log().requires_grad_()
    optimizer = torch.optim.LBFGS([weight, intercept], lr=1., max_iter=65,
                                  line_search_fn="strong_wolfe", tolerance_grad=1e-7)

    def closure():
        optimizer.zero_grad()
        logits = x @ weight + intercept
        bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)
        objective = bce + 0.5 * penalty * weight.square().sum(dim=0).mean()
        objective.backward()
        return objective

    optimizer.step(closure)
    return weight.detach(), intercept.detach()


def fit_and_evaluate(features, rows, labels, out):
    targets = {split: torch.tensor([[int(r[k]) for k in labels] for r in group],
                                  dtype=torch.float32) for split, group in rows.items()}
    if any(not torch.all((v == 0) | (v == 1)) for v in targets.values()):
        raise ValueError("Expected binary labels")
    train, val = features["train"], features["val"]
    mean, scale = train.mean(0), train.std(0).clamp_min(1e-4)
    normalized = (train - mean) / scale
    _, singular, basis = torch.pca_lowrank(normalized, q=208, center=False, niter=3)
    pc_scale = (singular / (len(train) - 1) ** .5).clamp_min(1e-4)
    train_all = (normalized @ basis) / pc_scale
    val_y = targets["val"].numpy()
    selection_labels = np.flatnonzero(val_y.sum(axis=0) >= 8)
    if not len(selection_labels):
        raise ValueError("Insufficient validation positives for model selection")
    candidates = []
    best_ap = -1.
    for rank in (64, 192):
        for penalty in (.03, .15):
            w, b = fit_heads(train_all[:, :rank], targets["train"], penalty)
            state = {"format_version": 1, "labels": labels, "mean": mean, "scale": scale,
                     "basis": basis[:, :rank].contiguous(), "pc_scale": pc_scale[:rank].clone(),
                     "coefficients": w, "intercepts": b}
            scores = scores_from_features(val, state).numpy()
            ap = float(np.mean([average_precision(val_y[:, j], scores[:, j]) for j in selection_labels]))
            candidates.append({"rank": rank, "l2": penalty, "validation_supported_macro_ap": ap})
            if ap > best_ap:
                best_ap, best_state, best = ap, state, candidates[-1]
    val_scores = scores_from_features(val, best_state).numpy()
    operating = [operating_point(val_y[:, i], val_scores[:, i]) for i in range(len(labels))]
    best_state["thresholds"] = [q["threshold"] if q["review_enabled"] else None for q in operating]
    checkpoint = out / "head.pt.tmp"
    torch.save(best_state, checkpoint)
    checkpoint.replace(out / "head.pt")
    eval_thresholds = np.array([o["threshold"] for o in operating])
    enabled = np.array([o["review_enabled"] for o in operating])
    metrics = {"encoder": "ResNet-18, ImageNet-1K V1, frozen", "encoder_sha256": WEIGHTS_SHA256,
               "splits": {s: len(v) for s, v in rows.items()}, "model_selection": candidates,
               "selected": best, "train_support": dict(zip(labels, targets["train"].sum(0).int().tolist())),
               "threshold_selection": "Max validation F1 among qualified thresholds, or max validation F1 for descriptive evaluation only",
               "review_gate": {"min_val_positives": 8, "min_true_positives": 3, "min_precision": .35,
                               "min_precision_relative_to_prevalence": 1.5, "min_recall": .15},
               "validation_thresholds": dict(zip(labels, operating)),
               "review_enabled_labels": [k for k, eligible in zip(labels, enabled) if eligible]}
    for split in ("val", "test"):
        y = targets[split].numpy()
        scores = scores_from_features(features[split], best_state).numpy()
        predicted = scores >= eval_thresholds
        flagged = predicted & enabled
        per_label = {}
        for j, key in enumerate(labels):
            per_label[key] = {"average_precision": average_precision(y[:, j], scores[:, j]),
                              "prevalence": float(y[:, j].mean()), "threshold": float(eval_thresholds[j]),
                              "review_enabled": bool(enabled[j]), **decision_metrics(y[:, j], predicted[:, j])}
        metrics[split] = {
            "per_label": per_label,
            "macro_ap": float(np.mean([r["average_precision"] for r in per_label.values()])),
            "micro_ap": average_precision(y.ravel(), scores.ravel()),
            "macro_precision": float(np.mean([r["precision"] for r in per_label.values()])),
            "macro_recall": float(np.mean([r["recall"] for r in per_label.values()])),
            "macro_f1": float(np.mean([r["f1"] for r in per_label.values()])),
            "micro_decisions_at_eval_thresholds": decision_metrics(y, predicted),
            "micro_review_flags": decision_metrics(y, flagged),
            "studies_with_review_flags": int(np.count_nonzero(np.any(flagged, axis=1)))}
        temp = out / f"{split}_image_scores.tmp"
        with temp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["uid", "frontal_img", "flag_labels", *labels])
            for row, score_row, flags in zip(rows[split], scores, flagged, strict=True):
                writer.writerow([row["uid"], row["frontal_img"],
                                 "|".join(k for k, flag in zip(labels, flags) if flag), *score_row.tolist()])
        temp.replace(out / f"{split}_image_scores.csv")
    temporary = out / "metrics.json.tmp"
    temporary.write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(out / "metrics.json")
    print("Selected", best, flush=True)
    print("Review enabled", metrics["review_enabled_labels"], flush=True)
    print("Test", {k: v for k, v in metrics["test"].items() if k != "per_label"}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path.home() / "Desktop/depi/iu_xray_curated (3).zip")
    parser.add_argument("--dataset", type=Path, default=ROOT / "radiology_ready_dataset.csv")
    parser.add_argument("--splits", type=Path, default=ROOT / "outputs/report_model/data")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--features-only", action="store_true")
    args = parser.parse_args()
    if min(args.batch_size, args.threads) < 1:
        parser.error("The number of threads and batch size must be positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(17)
    args.output.mkdir(parents=True, exist_ok=True)
    labels, rows = read_data(args.dataset, args.splits)
    encoder = load_encoder(args.output)
    with zipfile.ZipFile(args.archive) as bundle:
        features = {split: features_for(bundle, data, encoder, args.output, split, args.batch_size)
                    for split, data in rows.items()}
    if not args.features_only:
        fit_and_evaluate(features, rows, labels, args.output)


if __name__ == "__main__":
    main()
