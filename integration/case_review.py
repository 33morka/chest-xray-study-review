"""Present finding-level comparisons as reviewable passages in the original report."""


# A model signal calls for review. It cannot establish a diagnosis or a missing finding.
_KINDS = {
    "possible_disagreement": (True, "الجملة تنفي العلامة، ونموذج الصورة رفع إشارة محتملة لها. راجع النص والصورة معًا."),
    "possible_omission": (True, "رفع نموذج الصورة إشارة محتملة. لم يستخرج قارئ التقرير جملة تذكر هذه العلامة صراحةً."),
    "needs_review": (True, "الصورة رفعت إشارة محتملة، والتقرير يشير إلى العلامة بصيغة غير مؤكدة."),
    "image_flag": (True, "رفع نموذج الصورة إشارة محتملة لهذه العلامة. يمكن للمراجع إضافة ملاحظته بعد فحص الصورة."),
    "both_flagged": (False, "التقرير يذكر العلامة، ونموذج الصورة رفع إشارة للاسم نفسه."),
    "report_only": (False, "التقرير يذكر العلامة. عدم صدور تنبيه من الصورة لا يستبعد وجودها."),
    "report_uncertain": (False, "التقرير يستخدم صيغة غير مؤكدة عند ذكر العلامة."),
    "no_alert": (False, "ينفي التقرير هذه العلامة. لم يصدر عنها تنبيه من نموذج الصورة."),
}
_PRIORITY = {kind: index for index, kind in enumerate(_KINDS)}


def _issue(row):
    kind = row["comparison"]
    attention, reason = _KINDS[kind]
    if row["report_status"] == "conflicting":
        reason = "للعلامة صياغات مختلفة في التقرير. راجع السياق والجهة والتوقيت عند تفسير الجمل."
        if row["flagged"]:
            reason += " رفع نموذج الصورة إشارة محتملة للاسم نفسه."
    elif kind == "needs_review" and row["report_status"] == "not_mentioned":
        reason = "رفع النموذجان إشارة محتملة، لكن قارئ التقرير لم يحدّد جملة صريحة يمكن إرفاقها."
    return {
        "key": row["key"], "name_ar": row["name_ar"], "name_en": row["name_en"],
        "kind": kind, "reason": reason, "attention": attention,
    }


def _sort_key(issue):
    return _PRIORITY[issue["kind"]], issue["key"]


def build_case_review(report, results):
    """Return disjoint, editable source spans plus image signals with no source span.

    Offsets are half-open Python Unicode code-point offsets in the exact report.
    Each sentence has at most one issue per finding. Repeated text at different
    offsets remains independently editable.
    """
    unlocated = []
    quotes = []
    for row in results:
        if not row["evidence"]:
            if row["flagged"]:
                unlocated.append({"id": "finding-" + row["key"], **_issue(row)})
            continue
        issue = _issue(row)
        for quote in row["evidence"]:
            start, end = quote["start"], quote["end"]
            if not (0 <= start < end <= len(report) and report[start:end] == quote["text"]):
                raise ValueError("Report evidence must match an exact span of the original report.")
            quotes.append((start, end, issue))

    # Different labels and aliases can share or overlap one passage. Turn these
    # intervals into disjoint ranges so a review decision cannot edit text twice.
    passages = []
    for start, end, issue in sorted(quotes, key=lambda item: item[:2]):
        if passages and start < passages[-1]["end"]:
            group = passages[-1]
            group["end"] = max(group["end"], end)
        else:
            group = {"start": start, "end": end, "issues": {}}
            passages.append(group)
        group["issues"][issue["key"]] = issue

    sentences = []
    for group in passages:
        start, end = group["start"], group["end"]
        sentences.append({
            "id": f"s-{start}-{end}", "start": start, "end": end, "text": report[start:end],
            "issues": sorted(group["issues"].values(), key=_sort_key),
        })
    return {
        "sentences": sentences,
        "unlocated": sorted(unlocated, key=_sort_key),
        "counts": {
            "sentences_requiring_review": sum(any(i["attention"] for i in s["issues"]) for s in sentences),
            "unlocated_requiring_review": sum(i["attention"] for i in unlocated),
        },
    }
