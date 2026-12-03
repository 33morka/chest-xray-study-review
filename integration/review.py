"""Compare image flags with the original English report at finding level."""

import re
from collections import Counter
from functools import lru_cache

from .case_review import build_case_review
from .text_model import ROOT, predict_report


PRIORITY = (
    "possible_disagreement", "possible_omission", "needs_review", "both_flagged",
    "image_flag", "report_only", "report_uncertain", "no_alert", "image_no_flag",
)
SECTIONS = re.compile(
    r"\b(findings|impression|conclusions?|indications?|history|comparison|technique)\s*:",
    re.IGNORECASE,
)


def validate_report(report, limit):
    if not isinstance(report, str) or len(report) > limit:
        raise ValueError(f"أدخل تقريرًا نصيًا في حدود {limit} حرفًا.")
    if report.strip() and not re.search(r"[a-z]{2}", report, re.IGNORECASE | re.ASCII):
        raise ValueError("قراءة التقرير مدعومة بالإنجليزي. ارفع الصورة وحدها أو أضف التقرير بالإنجليزي.")


def compare_finding(image_flag, status, text_hint):
    if status == "no_report":
        return "image_flag" if image_flag else "image_no_flag"
    if image_flag:
        if status == "negated":
            return "possible_disagreement"
        if status == "not_mentioned":
            # A lexical classifier can recognize wording the auditable extractor has missed.
            return "needs_review" if text_hint else "possible_omission"
        return "both_flagged" if status == "affirmed" else "needs_review"
    if status == "affirmed":
        return "report_only"
    if status in {"conflicting", "uncertain"} or (status == "not_mentioned" and text_hint):
        return "report_uncertain"
    return "no_alert"


def review_study(image, report="", model=None):
    from .report_text import LABELS, current_report_text, extract_report
    from .vision import load_model, predict_image

    validate_report(report, 30000)
    has_report = bool(report.strip())
    current = current_report_text(report) if has_report else ""
    if has_report and not re.search(r"[a-z]{2}", current, re.I | re.ASCII):
        raise ValueError("أضف وصف الأشعة الحالي أو الخلاصة لمقارنتهما بالصورة، أو جرّب الصورة وحدها.")
    image_results = predict_image(image, load_model() if model is None else model)
    evidence = extract_report(report) if has_report else {}
    text_results = predict_report(current) if has_report else {}
    keys = LABELS.keys()
    if image_results.keys() != keys or (has_report and (evidence.keys() != keys or text_results.keys() != keys)):
        raise RuntimeError("The image, report and evidence models must share the same finding keys.")

    results = []
    for key, names in LABELS.items():
        visual = image_results[key]
        entry = evidence.get(key, {"status": "no_report", "evidence": []})
        hint = text_results.get(key, {"score": None, "flagged": False})
        comparison = compare_finding(visual["flagged"], entry["status"], hint["flagged"])
        results.append({
            "key": key, "name_en": names["en"], "name_ar": names["ar"], **visual,
            "report_status": entry["status"], "evidence": entry["evidence"],
            "text_score": hint["score"], "text_flagged": hint["flagged"], "comparison": comparison,
        })
    results.sort(key=lambda row: (PRIORITY.index(row["comparison"]), row["name_en"]))
    return {"has_report": has_report, "results": results,
            "summary": dict(Counter(row["comparison"] for row in results)),
            "case_review": build_case_review(report, results)}


@lru_cache(maxsize=1)
def load_summarizer():
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    checkpoint = ROOT / "outputs/report_model/seq2seq/checkpoint"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint, local_files_only=True).eval()
    return tokenizer, model


def summarize_report(report):
    """Keep the supplied impression when available. Never use generated text as evidence."""
    validate_report(report, 8000)
    headings = list(SECTIONS.finditer(report))
    sections = {}
    for i, heading in enumerate(headings):
        end = headings[i + 1].start() if i + 1 < len(headings) else len(report)
        value = report[heading.end():end].strip()
        if value:
            sections.setdefault(heading[1].lower(), []).append(value)
    original = sections.get("impression") or sections.get("conclusion") or sections.get("conclusions")
    if original:
        return {"summary": "\n".join(original), "method": "original_impression"}
    findings = "\n".join(sections.get("findings", [])) if headings else report.strip()
    if not findings:
        raise ValueError("أضف وصف الأشعة (Findings) أو الخلاصة (Impression) عشان نعرض الملخص.")
    import torch
    from report_model.seq2seq import PREFIX, SOURCE_LENGTH
    tokenizer, model = load_summarizer()
    encoded = tokenizer(PREFIX + findings, return_tensors="pt")
    if encoded.input_ids.shape[-1] > SOURCE_LENGTH:
        raise ValueError("الوصف أطول من سعة موديل التلخيص. أدخل فقرة Findings أقصر. مراجعة التقرير الكامل متاحة.")
    with torch.inference_mode():
        generated = model.generate(**encoded)
    return {"summary": tokenizer.decode(generated[0], skip_special_tokens=True), "method": "t5_findings"}
