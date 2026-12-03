"""Replay the held-out paired studies and exercise optional-report review with one image."""

import argparse
import csv
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

from .report_text import LABELS, extract_report
from .review import review_study
from .text_model import ROOT
from .vision import UnsupportedImageError, load_model


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def choose_example(candidate, result, report):
    flagged = [item for item in result["results"] if item["flagged"]]
    # The demonstration illustrates a single review decision on an unchanged source report.
    passages = result["case_review"]["sentences"]
    actionable = [s for s in passages if any(i["attention"] for i in s["issues"])]
    for item in flagged:
        label = item["key"]
        term = LABELS[label]["en"]
        if extract_report(f"No {term}.")[label]["status"] == "negated":
            rank = 2 if item["comparison"] == "both_flagged" else 1
            if (len(flagged) == len(actionable) == 1 and item["comparison"] == "possible_disagreement"
                    and len(actionable[0]["issues"]) == 1 and len(actionable[0]["text"]) <= 55
                    and "XXXX" not in report and "[UNK]" not in report):
                rank = 3
            if rank > candidate[0]:
                return rank, label
    return candidate[0], None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path.home() / "Desktop/depi/iu_xray_curated (3).zip")
    args = parser.parse_args()
    output = ROOT / "outputs/integration"
    by_uid = {row["uid"]: row for row in read_csv(ROOT / "radiology_ready_dataset.csv")}
    held_out = read_csv(ROOT / "outputs/report_model/data/test.csv")
    model = load_model()
    outcomes, by_study = Counter(), Counter()
    rejected = 0
    selected = (0, None)
    saved = None
    with zipfile.ZipFile(args.archive) as archive:
        with archive.open("reports_curated.csv") as member:
            with io.TextIOWrapper(member, encoding="utf-8-sig", newline="") as source:
                originals = {r["uid"]: (r["findings_raw"], r["impression_raw"]) for r in csv.DictReader(source)}
        for number, pair in enumerate(held_out, start=1):
            uid = pair["uid"]
            filename = by_uid[uid]["frontal_img"]
            image = archive.read("images_384/" + filename)
            findings, impression = originals[uid]
            report = f"Findings: {findings}\nImpression: {impression}"
            try:
                result = review_study(image, report, model)
            except UnsupportedImageError:
                rejected += 1
                continue
            if not result["has_report"] or {row["key"] for row in result["results"]} != LABELS.keys():
                raise AssertionError(f"Incomplete paired review for study {uid}")
            outcomes.update(result["summary"])
            by_study.update(result["summary"].keys())
            for row in result["results"]:
                for quote in row["evidence"]:
                    if report[quote["start"]:quote["end"]] != quote["text"]:
                        raise AssertionError(f"Evidence does not match its source in study {uid}")
            if selected[0] < 3:
                rank, key = choose_example(selected, result, report)
                if saved is None or key is not None:
                    saved = (uid, image, report, result)
                    selected = (rank, key)
            if number % 100 == 0:
                print(f"Reviewed {number}/{len(held_out)} matched image/report pairs", flush=True)
    uid, image, report, original = saved
    image_only = review_study(image, "", model)
    original_scores = {row["key"]: row["score"] for row in original["results"]}
    assert not image_only["has_report"]
    assert all(abs(row["score"] - original_scores[row["key"]]) < 1e-5
               and row["report_status"] == "no_report" for row in image_only["results"])
    controlled = {}
    label = selected[1]
    if label is not None:
        term = LABELS[label]["en"]
        for text in (f"No {term}.", f"Possible {term}.", "The trachea is midline."):
            answer = review_study(image, text, model)
            row = next(item for item in answer["results"] if item["key"] == label)
            controlled[text] = {"report_status": row["report_status"], "comparison": row["comparison"]}
        assert controlled[f"No {term}."]["comparison"] == "possible_disagreement"
        assert controlled[f"Possible {term}."]["comparison"] == "needs_review"
        assert controlled["The trachea is midline."]["report_status"] == "not_mentioned"
        assert controlled["The trachea is midline."]["comparison"] in {"possible_omission", "needs_review"}
    example = output / "example"
    example.mkdir(exist_ok=True, parents=True)
    (example / "frontal.png").write_bytes(image)
    (example / "report.txt").write_text(report + "\n", encoding="utf-8")
    audit = {
        "paired_studies": len(held_out) - rejected, "rejected_by_input_screen": rejected,
        "split": "test", "labels_per_study": len(LABELS),
        "report_input": "findings_raw and impression_raw from reports_curated.csv, matched by uid",
        "comparison_counts": dict(outcomes), "studies_with_each_outcome": dict(by_study),
        "interpretation": "Counts describe system output, not adjudicated discrepancy accuracy.",
        "example_uid": uid, "example_label": label, "image_only_verified": True,
        "controlled_text_checks": controlled,
    }
    (output / "paired_review_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
