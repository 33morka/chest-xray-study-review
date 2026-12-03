"""Regression tests for sentence counts, anchoring, and review decision identifiers."""

import unittest

from integration.case_review import build_case_review
from integration.report_text import LABELS, extract_report
from integration.review import compare_finding


def result(key, flagged, status, evidence=(), text_hint=False):
    names = LABELS[key]
    return {
        "key": key, "name_en": names["en"], "name_ar": names["ar"], "flagged": flagged,
        "report_status": status, "evidence": list(evidence),
        "comparison": compare_finding(flagged, status, text_hint),
    }


class CaseReviewTests(unittest.TestCase):
    def test_repeated_sentence_multiple_findings_and_unicode_offsets(self):
        sentence = "No pleural effusion or pneumothorax."
        report = f"🔎 Findings: {sentence}\nImpression: {sentence}"
        mentions = extract_report(report)
        rows = [result(key, True, mentions[key]["status"], mentions[key]["evidence"])
                for key in ("lbl_pneumothorax", "lbl_pleural_effusion")]
        case = build_case_review(report, rows)
        self.assertEqual(case["counts"], {"sentences_requiring_review": 2, "unlocated_requiring_review": 0})
        self.assertEqual([s["start"] for s in case["sentences"]], [report.index(sentence), report.rindex(sentence)])
        for entry in case["sentences"]:
            self.assertEqual(entry["id"], f"s-{entry['start']}-{entry['end']}")
            self.assertEqual(report[entry["start"]:entry["end"]], entry["text"])
            self.assertEqual([i["kind"] for i in entry["issues"]], ["possible_disagreement"] * 2)
        self.assertEqual(case, build_case_review(report, list(reversed(rows))))

    def test_overlapping_quotes_deduplicated_adjacent_quotes_kept(self):
        # Deliberately nested and partially overlapping source ranges.
        report = "ABCDEFGHIJKLM"
        def quote(start, end):
            return {"start": start, "end": end, "text": report[start:end], "status": "negated"}
        rows = [
            result("lbl_atelectasis", True, "negated", [quote(0, 5), quote(0, 5), quote(1, 3)]),
            result("lbl_pleural_effusion", True, "negated", [quote(4, 8), quote(8, 10)]),
        ]
        case = build_case_review(report, rows)
        self.assertEqual([s["text"] for s in case["sentences"]], ["ABCDEFGH", "IJ"])
        self.assertEqual([len(s["issues"]) for s in case["sentences"]], [2, 1])
        self.assertEqual(case["counts"]["sentences_requiring_review"], 2)

    def test_unlocated_and_neutral_evidence(self):
        report = "Findings: Cardiomegaly. Possible atelectasis."
        parsed = extract_report(report)
        rows = [
            result("lbl_cardiomegaly", False, "affirmed", parsed["lbl_cardiomegaly"]["evidence"]),
            result("lbl_atelectasis", True, "uncertain", parsed["lbl_atelectasis"]["evidence"]),
            result("lbl_pleural_effusion", True, "not_mentioned"),
            result("lbl_pneumothorax", True, "not_mentioned", text_hint=True),
            result("lbl_lung_mass", False, "not_mentioned", text_hint=True),
        ]
        case = build_case_review(report, rows)
        self.assertEqual(case["counts"], {"sentences_requiring_review": 1, "unlocated_requiring_review": 2})
        self.assertFalse(case["sentences"][0]["issues"][0]["attention"])
        self.assertEqual(case["sentences"][1]["issues"][0]["kind"], "needs_review")
        self.assertEqual([i["kind"] for i in case["unlocated"]], ["possible_omission", "needs_review"])

    def test_mixed_direction_is_not_a_definite_contradiction(self):
        report = "No right pleural effusion. Left pleural effusion is present."
        parsed = extract_report(report)["lbl_pleural_effusion"]
        self.assertEqual(parsed["status"], "conflicting")
        case = build_case_review(report, [result("lbl_pleural_effusion", True, "conflicting", parsed["evidence"])])
        self.assertEqual([s["issues"][0]["kind"] for s in case["sentences"]], ["needs_review", "needs_review"])

    def test_image_only_and_invalid_source(self):
        rows = [result("lbl_atelectasis", True, "no_report"), result("lbl_lung_mass", False, "no_report")]
        case = build_case_review("", rows)
        self.assertEqual(case["sentences"], [])
        self.assertEqual([i["id"] for i in case["unlocated"]], ["finding-lbl_atelectasis"])
        self.assertEqual(case["counts"]["unlocated_requiring_review"], 1)
        wrong = [{"start": 0, "end": 3, "text": "yes", "status": "negated"}]
        with self.assertRaisesRegex(ValueError, "exact span"):
            build_case_review("not", [result("lbl_atelectasis", True, "negated", wrong)])


if __name__ == "__main__":
    unittest.main()
