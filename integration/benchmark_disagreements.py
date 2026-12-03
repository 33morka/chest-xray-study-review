"""Measure responses to controlled report negations with the image and models fixed."""

import argparse
import csv
import io
import json
import zipfile
from collections import Counter
from pathlib import Path

from .report_text import LABELS
from .review import review_study
from .text_model import ROOT
from .verify import read_csv
from .vision import UnsupportedImageError, load_model


# Wording for labels whose display name alone does not express a radiographic finding.
TERMS = {
    "lbl_spine_degen": "degenerative changes of the thoracic spine",
    "lbl_surgical_hardware": "sternotomy wires or surgical clips",
    "lbl_critical_devices": "central venous catheter or endotracheal tube",
    "lbl_lymph_node_calcification": "calcified hilar lymph nodes",
    "lbl_aortic_calcification": "aortic calcification",
    "lbl_copd_features": "chronic obstructive pulmonary disease",
}


def controlled_report(original, row):
    # Replace the sentences supporting this one target in both findings and impression.
    # A replaced sentence can contain other labels, so only the target is evaluated.
    key = row["key"]
    negative = "No evidence of " + TERMS.get(key, LABELS[key]["en"].lower()) + "."
    spans = sorted({(e["start"], e["end"]) for e in row["evidence"]}, reverse=True)
    for start, end in spans:
        original = original[:start] + negative + original[end:]
    return original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path.home() / "Desktop/depi/iu_xray_curated (3).zip")
    args = parser.parse_args()
    metadata = {r["uid"]: r for r in read_csv(ROOT / "radiology_ready_dataset.csv")}
    held_out = read_csv(ROOT / "outputs/report_model/data/test.csv")
    model = load_model()
    counts, included = Counter(), set()
    with zipfile.ZipFile(args.archive) as archive:
        with archive.open("reports_curated.csv") as member:
            with io.TextIOWrapper(member, encoding="utf-8-sig", newline="") as stream:
                originals = {r["uid"]: r for r in csv.DictReader(stream)}
        for pair in held_out:
            uid = pair["uid"]
            gold = metadata[uid]
            raw = originals[uid]
            original = f"Findings: {raw['findings_raw']}\nImpression: {raw['impression_raw']}"
            image = archive.read("images_384/" + gold["frontal_img"])
            try:
                rows = review_study(image, original, model)["results"]
            except UnsupportedImageError:
                counts["rejected_by_input_screen"] += 1
                continue
            for row in rows:
                key = row["key"]
                if gold[key] != "1" or row["report_status"] != "affirmed":
                    continue
                included.add(uid)
                edited = controlled_report(original, row)
                changed = next(r for r in review_study(image, edited, model)["results"] if r["key"] == key)
                assert row["flagged"] == changed["flagged"]
                counts["edits"] += 1
                counts["alert_enabled_edits"] += row["review_enabled"]
                counts["image_flagged"] += row["flagged"]
                counts["negation_recognized"] += changed["report_status"] == "negated"
                counts["new_disagreement"] += (changed["comparison"] == "possible_disagreement"
                                                and row["comparison"] != "possible_disagreement")
    summary = {
        "split": "Previously evaluated test split, frozen models and settings",
        "studies_screened": len(held_out), "studies_with_eligible_edits": len(included), **counts,
        "eligibility": "All study-label pairs with a positive CSV annotation and an affirmed original report mention in studies accepted by the input screen; no disease-score filter.",
        "unit": "One edited report per eligible study-label pair; different versions may share an image.",
        "interpretation": "Synthetic negations based on supplied labels. This does not measure accuracy on naturally occurring reporting errors.",
    }
    output = ROOT / "outputs/integration/negation_benchmark.json"
    output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
