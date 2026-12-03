"""Review two uploaded views alongside the supplied English radiology report."""

from functools import lru_cache
import math
import re

import torch
from torch.nn import functional as F

from report_model.baseline import terms

from .report_text import current_report_text
from .train_two_view import EXPERIMENT, project
from .vision import OUTPUT, check_color, encode, image_tensor, load_encoder, reference_distance


PLAIN = {
    "cardiomegaly": "an enlarged heart",
    "bilateral pleural effusions": "fluid around both lungs",
    "pleural effusions": "fluid around the lungs",
    "pleural effusion": "fluid around the lung",
    "pneumothorax": "air between the lung and chest wall",
    "pulmonary edema": "fluid buildup in the lung tissue",
    "atelectasis": "an area of lung that is not fully inflated",
    "basilar": "at the lung base",
    "thoracic spine": "spine in the upper and middle back",
}
GLOSSARY = re.compile(r"\b(?:" + "|".join(sorted(PLAIN, key=len, reverse=True)) + r")\b", re.I)
HEADINGS = re.compile(r"\b(findings|impressions?|conclusions?|observations|history|comparison|technique|indications?|recommendations?)\s*:", re.I)


def explain_report(report):
    current = current_report_text(report)
    if not re.search(r"[A-Za-z]{2}", current):
        raise ValueError("Add the English Findings or Impression from the original report.")
    parts = list(HEADINGS.finditer(report))
    source = []
    for i, heading in enumerate(parts):
        end = parts[i + 1].start() if i + 1 < len(parts) else len(report)
        if heading[1].lower() in {"findings", "observations", "impression", "impressions", "conclusion", "conclusions", "recommendations"}:
            text = report[heading.end():end].strip()
            if text:
                source.append({"section": heading[1].title(), "text": text})
    if not source:
        source.append({"section": "Report", "text": current.strip()})
    # Keep the original wording and its grammar. Explain selected terms in place rather than rewriting assertions.
    summary = [{**part, "text": GLOSSARY.sub(lambda m: f"{m[0]} ({PLAIN[m[0].lower()]})", part["text"])}
               for part in source]
    return summary, source, current


@lru_cache(maxsize=1)
def load_paired_model():
    torch.set_num_threads(min(torch.get_num_threads(), 6))
    runtime = torch.load(EXPERIMENT / "runtime.pt", weights_only=True, map_location="cpu")
    state = torch.load(EXPERIMENT / "both.pt", weights_only=True, map_location="cpu")
    return load_encoder(OUTPUT), state, runtime


@torch.inference_mode()
def review_pair(frontal, lateral, report):
    summary, source, current = explain_report(report)
    encoder, state, runtime = load_paired_model()
    inputs = [frontal, lateral]
    tensors = []
    for view, image in zip(("frontal", "lateral"), inputs, strict=True):
        try:
            check_color(image)
            tensors.append(image_tensor(image))
        except (ValueError, OSError) as exc:
            raise ValueError(f"The {view} upload could not be verified. Use an original chest X-ray image.") from exc
    if torch.equal(*tensors):
        raise ValueError("Upload two different images. One must be the frontal view and the other the lateral view.")
    features = encode(encoder, torch.stack(tensors))
    for i, view in enumerate(("frontal", "lateral")):
        screen = runtime["screen"][view]
        distance = reference_distance(features[i:i+1], screen["references"]).item()
        other = runtime["screen"]["lateral" if i == 0 else "frontal"]
        other_distance = reference_distance(features[i:i+1], other["references"]).item()
        if not math.isfinite(distance) or distance > screen["cutoff"] or other_distance + 0.015 < distance:
            raise ValueError(f"The {view} view could not be verified. Check the view and upload the original X-ray.")
    predicted = project(features.reshape(1, -1), state)
    vector = torch.zeros(len(runtime["vocabulary"]))
    for term, count in terms(current).items():
        if term in runtime["vocabulary"]:
            vector[runtime["vocabulary"][term]] = (1 + math.log(count)) * runtime["idf"][term]
    if not vector.any():
        note = "The model could not compare the wording in this report. Review the report and both views directly."
    elif float(predicted @ F.normalize(vector, dim=0)) < runtime["low_alignment"]:
        note = "The image-to-report model found unusually low text similarity. Verify the study pairing and review both views with the source report."
    else:
        note = "Both views were processed. The experimental model provides a report-level similarity check. Review each finding against the original images."
    return {"patient_summary": summary, "doctor_notes": source, "image_note": note}
