"""Build the export from original text, model-linked evidence, and explicit reviewer input."""

from collections import Counter


def checked_text(value, limit, name):
    if not isinstance(value, str) or len(value) > limit:
        raise ValueError(f"قيمة {name} غير صالحة أو أطول من الحد المتاح.")
    return value


def build_review_document(report, case_review, decisions=None, notes="", draft=""):
    checked_text(report, 30000, "التقرير")
    checked_text(notes, 4000, "الملاحظات")
    checked_text(draft, 30000, "المسودة")
    has_report = bool(report.strip())
    if has_report and draft.strip():
        raise ValueError("عدّل الجملة المحددة في التقرير. حقل المسودة المستقلة مخصّص للصورة وحدها.")
    if decisions is None:
        decisions = []
    if not isinstance(decisions, list) or len(decisions) > 1000:
        raise ValueError("تجاوزت قرارات المراجعة العدد المتاح أو وصلت بصيغة غير صالحة.")

    sentences = case_review["sentences"]
    unlocated = case_review["unlocated"]
    source_ids = {s["id"] for s in sentences}
    all_ids = source_ids | {item["id"] for item in unlocated}
    choices = {}
    replacement_chars = 0
    for choice in decisions:
        if not isinstance(choice, dict):
            raise ValueError("قرار مراجعة غير صالح.")
        item_id = choice.get("id")
        state = choice.get("state")
        if (not isinstance(item_id, str) or item_id not in all_ids or item_id in choices
                or state not in ("keep", "edit", "defer")):
            raise ValueError("تعذّر ربط القرار بنص الدراسة الحالية.")
        replacement = checked_text(choice.get("replacement", ""), 30000, "التعديل")
        if state == "edit" and (item_id not in source_ids or not replacement.strip()):
            raise ValueError("اكتب النص البديل للجملة قبل تنزيل الملف.")
        if state != "edit" and replacement:
            raise ValueError("النص البديل يتطلّب اختيار تعديل الجملة.")
        replacement_chars += len(replacement)
        choices[item_id] = (state, replacement)
    if replacement_chars > 60000:
        raise ValueError("إجمالي نصوص التعديلات أطول من الحد المتاح.")

    parts, items = [], []
    cursor = 0
    for sentence in sorted(sentences, key=lambda s: s["start"]):
        start, end = sentence["start"], sentence["end"]
        if not cursor <= start < end <= len(report) or report[start:end] != sentence["text"]:
            raise ValueError("تغيّر نص التقرير. راجع الدراسة مجددًا قبل التصدير.")
        state, replacement = choices.get(sentence["id"], ("pending", ""))
        original = report[start:end]
        parts.extend((report[cursor:start], replacement if state == "edit" else original))
        cursor = end
        if state != "pending" or any(issue["attention"] for issue in sentence["issues"]):
            issues = [i for i in sentence["issues"] if i["attention"]] or sentence["issues"]
            items.append({
                "source": "sentence", "original": original, "replacement": replacement, "state": state,
                "label": "، ".join(dict.fromkeys(issue["name_ar"] for issue in issues)),
                "issues": list(dict.fromkeys(issue["reason"] for issue in issues)),
            })
    parts.append(report[cursor:])

    for finding in unlocated:
        state, _ = choices.get(finding["id"], ("pending", ""))
        if finding["attention"] or state != "pending":
            items.append({"source": "unlocated", "original": "", "label": finding["name_ar"],
                          "issues": [finding["reason"]], "state": state, "replacement": ""})
    counts = Counter(item["state"] for item in items)
    return {
        "original_report": report, "reviewed_report": "".join(parts) if has_report else draft,
        "has_report": has_report, "notes": notes, "items": items,
        "counts": {state: counts[state] for state in ("keep", "edit", "defer", "pending")},
    }
