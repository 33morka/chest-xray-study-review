"""Prepare report-summarization data from the released study-level split."""

import argparse
import csv
import io
import json
import tempfile
import zipfile
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[1]
TEXT_FIELDS = ("findings_target", "impression_target")
SPLITS = ("train", "val", "test")


def read_studies(stream, fields, source):
    reader = csv.DictReader(stream)
    required = {"uid", *fields}
    missing = required.difference(reader.fieldnames or ())
    if missing:
        raise ValueError(f"{source} lacks columns {sorted(missing)}")
    studies = {}
    for row in reader:
        uid = row["uid"]
        if not uid or not uid.strip() or uid in studies:
            raise ValueError(f"Empty or duplicate uid in {source} at line {reader.line_num}: {uid!r}")
        for field in fields:
            if not (row[field] or "").strip():
                raise ValueError(f"Empty {field} in {source} for uid {uid!r}")
        studies[uid] = {key: row[key] for key in ("uid", *fields)}
    return studies


def normalized(text):
    return " ".join(text.casefold().split())


def prepare(dataset, archive, output_dir):
    with dataset.open(encoding="utf-8-sig", newline="") as source:
        studies = read_studies(source, TEXT_FIELDS, dataset)
    with zipfile.ZipFile(archive) as bundle, bundle.open("reports_curated.csv") as member:
        with io.TextIOWrapper(member, encoding="utf-8-sig", newline="") as source:
            assignments = read_studies(source, ("split",), "reports_curated.csv")
    if studies.keys() != assignments.keys():
        raise ValueError(
            f"Unmatched uids: {len(studies.keys() - assignments.keys())} only in dataset, "
            f"{len(assignments.keys() - studies.keys())} only in reports_curated.csv"
        )
    groups = {split: [] for split in SPLITS}
    for uid, row in studies.items():
        split = assignments[uid]["split"]
        if split not in groups:
            raise ValueError(f"Unknown split {split!r} for uid {uid!r}")
        groups[split].append(row)
    if not all(groups.values()):
        raise ValueError("The supplied split must contain train, val, and test studies.")
    train_findings = {normalized(row["findings_target"]) for row in groups["train"]}
    summary = {}
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir) as temporary_dir:
        stage = Path(temporary_dir)
        for split, rows in groups.items():
            with (stage / f"{split}.csv").open("w", encoding="utf-8", newline="") as dest:
                writer = csv.DictWriter(dest, fieldnames=("uid", *TEXT_FIELDS))
                writer.writeheader()
                writer.writerows(rows)
            summary[split] = {
                "studies": len(rows),
                "findings_with_unk": sum("[UNK]" in row["findings_target"] for row in rows),
                "impressions_with_unk": sum("[UNK]" in row["impression_target"] for row in rows),
            }
            if split != "train":
                summary[split]["findings_already_in_train"] = sum(
                    normalized(row["findings_target"]) in train_findings for row in rows
                )
        (stage / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        for path in stage.iterdir():
            path.replace(output_dir / path.name)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=PROJECT / "radiology_ready_dataset.csv")
    parser.add_argument("--archive", type=Path, default=Path.home() / "Desktop/depi/iu_xray_curated (3).zip")
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "outputs/report_model/data")
    args = parser.parse_args()
    print(json.dumps(prepare(args.dataset, args.archive, args.output_dir), indent=2))
