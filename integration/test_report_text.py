"""Exercise assertion scope, exact evidence, and the entire CSV label vocabulary."""

import unittest

from integration.report_text import LABELS, current_report_text, extract_report


class ReportTextTests(unittest.TestCase):
    def check_status(self, text, **expected):
        output = extract_report(text)
        for short, status in expected.items():
            with self.subTest(label=short, text=text):
                item = output["lbl_" + short]
                self.assertEqual(item["status"], status)
                for quote in item["evidence"]:
                    self.assertEqual(quote["text"], text[quote["start"]:quote["end"]])

    def test_vocabulary(self):
        examples = {
            "spine_degen": "Degenerative changes of the thoracic spine.",
            "airspace_opacity": "There is right lower lobe consolidation.",
            "granuloma": "Calcified granulomas in both lungs.",
            "atelectasis": "Mild bibasilar atelectasis.",
            "low_lung_volumes": "The lung bases show low lung volumes.",
            "hyperinflation": "The lungs are hyperexpanded.",
            "cardiomegaly": "The cardiac silhouette is mildly enlarged.",
            "pulmonary_scarring": "Stable bibasilar scarring.",
            "surgical_hardware": "The sternotomy wires are intact.",
            "fracture": "Healing left rib fracture.",
            "pleural_effusion": "Small left pleural effusion.",
            "pulmonary_nodule": "A solitary right upper lobe nodule.",
            "emphysema": "Upper-lobe predominant emphysema.",
            "critical_devices": "Endotracheal tube projects above the carina.",
            "lymph_node_calcification": "Calcified right hilar lymph nodes.",
            "aortic_calcification": "Atherosclerotic calcifications of the thoracic aorta.",
            "pulmonary_edema": "There is interstitial edema.",
            "diaphragm_elevation": "Elevation of the right hemidiaphragm.",
            "hiatal_hernia": "Moderate hiatal hernia.",
            "copd_features": "Findings of chronic obstructive pulmonary disease.",
            "pulmonary_congestion": "Pulmonary vascular congestion.",
            "pulmonary_fibrosis": "Diffuse interstitial fibrosis.",
            "lung_mass": "A soft tissue mass in the left upper lobe.",
            "pleural_thickening": "Bilateral apical pleural thickening.",
            "pneumothorax": "A tiny left apical pneumothorax.",
        }
        self.assertEqual(set(LABELS), {"lbl_" + label for label in examples})
        for label, sentence in examples.items():
            self.check_status(sentence, **{label: "affirmed"})

    def test_general_normal_clears_no_labels(self):
        for text in ("", "Clear lungs. No acute cardiopulmonary disease."):
            self.assertTrue(all(i == {"status": "not_mentioned", "evidence": []}
                                for i in extract_report(text).values()))
        self.check_status("Normal heart size. Lungs clear.", cardiomegaly="negated", pleural_effusion="not_mentioned")

    def test_coordinated_negation_and_shared_predicate(self):
        self.check_status("No focal consolidation, pleural effusion or pneumothorax.",
                          airspace_opacity="negated", pleural_effusion="negated", pneumothorax="negated")
        self.check_status("Pleural effusion and pneumothorax are not seen.",
                          pleural_effusion="negated", pneumothorax="negated")

    def test_uncertainty_and_qualification(self):
        self.check_status("Cannot exclude a small pleural effusion or atelectasis.",
                          pleural_effusion="uncertain", atelectasis="uncertain")
        self.check_status("No definite pneumothorax. No large pleural effusion.",
                          pneumothorax="uncertain", pleural_effusion="uncertain")
        self.check_status("Calcified pulmonary nodule versus granuloma.",
                          pulmonary_nodule="uncertain", granuloma="uncertain")
        self.check_status("Pneumothorax cannot be excluded.", pneumothorax="uncertain")
        self.check_status("There is no evidence to suggest pulmonary edema.", pulmonary_edema="negated")
        self.check_status("[UNK] bilateral effusions.", pleural_effusion="uncertain")

    def test_qualifiers_do_not_cross_clauses(self):
        self.check_status("No pleural effusion, small left pneumothorax is present.",
                          pleural_effusion="negated", pneumothorax="affirmed")
        self.check_status("No pneumothorax is seen but a small pleural effusion cannot be excluded.",
                          pleural_effusion="uncertain", pneumothorax="negated")
        self.check_status("No effusion is present and there is left basilar atelectasis.",
                          pleural_effusion="negated", atelectasis="affirmed")
        self.check_status("There is no pneumothorax and there is a small pleural effusion.",
                          pneumothorax="negated", pleural_effusion="affirmed")
        self.check_status("No left effusion and a small right pleural effusion is present.",
                          pleural_effusion="conflicting")
        self.check_status("No effusion or pneumothorax, and mild bibasilar atelectasis.",
                          pleural_effusion="negated", pneumothorax="negated", atelectasis="uncertain")
        self.check_status("A tiny pleural effusion is not clearly seen.", pleural_effusion="uncertain")

    def test_past_and_current(self):
        self.check_status("History of pneumothorax. Prior study demonstrated a pleural effusion.",
                          pleural_effusion="not_mentioned", pneumothorax="not_mentioned")
        self.check_status("Compared to a previous film showing a pneumothorax.", pneumothorax="not_mentioned")
        self.check_status("The previously noted pneumothorax has resolved.", pneumothorax="negated")
        self.check_status("No significant interval change in left pleural effusion.", pleural_effusion="affirmed")
        self.check_status("History of surgery for lung mass.", lung_mass="not_mentioned")
        self.check_status("There is a history of left pneumothorax with residual pleural effusion.",
                          pneumothorax="not_mentioned", pleural_effusion="affirmed")
        self.check_status("Effusion seen previously has resolved.", pleural_effusion="negated")
        self.check_status("Pneumothorax was seen on the prior radiograph.", pneumothorax="not_mentioned")
        self.check_status("No evidence of change in small left pleural effusion.", pleural_effusion="affirmed")

    def test_mixed_laterality_requires_review(self):
        text = "No effusion on the left. Small right pleural effusion."
        result = extract_report(text)["lbl_pleural_effusion"]
        self.assertEqual("conflicting", result["status"])
        self.assertEqual(["negated", "affirmed"], [item["status"] for item in result["evidence"]])

    def test_no_off_target_inference(self):
        self.check_status("Pericardial effusion. Subcutaneous emphysema. Renal mass. Thyroid nodule.",
                          pleural_effusion="not_mentioned", emphysema="not_mentioned",
                          lung_mass="not_mentioned", pulmonary_nodule="not_mentioned")
        self.check_status("Bilateral airspace opacities.", pulmonary_edema="not_mentioned")

    def test_sections_and_evidence_offsets(self):
        report = ("Indication: History of pneumothorax. Comparison: Prior pulmonary edema.\n"
                  "FINDINGS:\n No pulmonary edema. A 1.2 cm pulmonary nodule.\n"
                  "Impression: Right pulmonary nodule. Recommendations: Assess for a lung mass.")
        self.check_status(report, pneumothorax="not_mentioned", pulmonary_edema="negated",
                          pulmonary_nodule="affirmed", lung_mass="not_mentioned")
        self.assertEqual(extract_report(report)["lbl_pulmonary_nodule"]["evidence"][0]["text"],
                         "A 1.2 cm pulmonary nodule.")
        self.assertEqual(current_report_text(report),
                         "No pulmonary edema. A 1.2 cm pulmonary nodule.\nRight pulmonary nodule.")
        self.assertEqual(current_report_text("HISTORY:\nKnown COPD."), "")


if __name__ == "__main__":
    unittest.main()
