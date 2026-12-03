import unittest

from integration.review_document import build_review_document


class ReviewDocumentTests(unittest.TestCase):
    def setUp(self):
        self.report = "📝 Findings: No effusion.\nImpression: No effusion."
        alert = {"attention": True, "reason": "إشارة من الصورة", "name_ar": "انصباب"}
        self.case = {"sentences": [], "unlocated": [{"id": "f-test", **alert}]}
        for i, start in enumerate((self.report.index("No effusion."), self.report.rindex("No effusion."))):
            self.case["sentences"].append({"id": f"s-{i}", "text": "No effusion.", "start": start,
                                           "end": start + len("No effusion."), "issues": [alert]})

    def test_keeps_original_and_revises_only_selected_occurrence(self):
        choices = [{"id": "s-1", "state": "edit", "replacement": "Recheck this finding."},
                   {"id": "f-test", "state": "defer"}]
        doc = build_review_document(self.report, self.case, choices, notes="second read")
        self.assertEqual(doc["original_report"], self.report)
        self.assertEqual(doc["reviewed_report"], "📝 Findings: No effusion.\nImpression: Recheck this finding.")
        self.assertEqual(doc["counts"], {"pending": 1, "keep": 0, "edit": 1, "defer": 1})
        self.assertEqual(doc["notes"], "second read")

    def test_keep_does_not_close_other_items(self):
        doc = build_review_document(self.report, self.case, [{"id": "s-0", "state": "keep"}])
        self.assertEqual(doc["reviewed_report"], self.report)
        self.assertEqual(doc["counts"]["pending"], 2)
        self.assertEqual(doc["counts"]["keep"], 1)

    def test_image_only_preserves_manual_draft_without_an_original(self):
        doc = build_review_document("", {"sentences": [], "unlocated": self.case["unlocated"]},
                                    draft="For a second review.")
        self.assertEqual((doc["original_report"], doc["reviewed_report"]), ("", "For a second review."))
        self.assertFalse(doc["has_report"])

    def test_rejects_unusable_edits_and_stale_source(self):
        for choices in ([{"id": "old-id", "state": "keep"}], [{"id": "s-1", "state": "edit", "replacement": " "}],
                        [{"id": "f-test", "state": "edit", "replacement": "wrong location"}],
                        [{"id": "s-0", "state": "keep"}] * 2):
            with self.subTest(choices=choices), self.assertRaises(ValueError):
                build_review_document(self.report, self.case, choices)
        with self.assertRaises(ValueError):
            build_review_document("X" + self.report, self.case)


if __name__ == "__main__":
    unittest.main()
