import unittest

import numpy as np
import pandas as pd

from support_ticket_classifier.optimization import grouped_folds
from support_ticket_classifier.quality import compare_templates, prepare_quality
from support_ticket_classifier.workbook import BODY, CATEGORY, LABELS


class DataQualityTest(unittest.TestCase):
    def test_duplicate_flags_and_original_labels(self):
        records = pd.DataFrame([
            ["Invoice 123 is overdue.", "Billing", "Low", "Neutral"],
            ["Invoice 123 is overdue.", "Billing", "High", "Negative"],
            ["Invoice 456 is overdue.", "Account", "High", "Urgent"],
            ["The dashboard is missing.", "Technical", "High", "Urgent"],
        ], columns=[BODY, *LABELS])
        before = records.copy(deep=True)

        cleaned, inventory, _, report = prepare_quality(records)

        pd.testing.assert_frame_equal(records, before)
        pd.testing.assert_frame_equal(cleaned[list(LABELS)], records[list(LABELS)])
        self.assertEqual(cleaned["source_row"].tolist(), [2, 3, 4, 5])
        self.assertEqual(cleaned["exact_body_records"].tolist(), [2, 2, 1, 1])
        self.assertEqual(cleaned["template_records"].tolist(), [3, 3, 3, 1])
        self.assertEqual(cleaned["category_training_eligible"].tolist(), [False, False, False, True])
        self.assertEqual(report["label_conflicts"]["category"]["templates"], 1)
        self.assertEqual(report["label_conflicts"]["priority"]["exact_bodies"], 1)
        self.assertEqual(report["label_conflicts"]["sentiment"]["exact_bodies"], 1)
        self.assertEqual(len(inventory), 2)

    def test_near_duplicate_group_can_have_two_consistent_categories(self):
        records = pd.DataFrame([
            ["We are getting intermittent 502 errors every few minutes about page loads failing",
             "Performance", "High", "Negative"],
            ["We are getting intermittent 403 errors on your rest api our automation fails",
             "Technical", "Low", "Neutral"],
        ], columns=[BODY, *LABELS])

        cleaned, _, pairs, report = prepare_quality(records)

        self.assertEqual(len(pairs), 1)
        self.assertTrue(pairs[0]["grouping_reason"])
        self.assertEqual(cleaned["template_id"].nunique(), 2)
        self.assertEqual(cleaned["validation_group"].nunique(), 1)
        self.assertTrue(cleaned["category_group_review"].all())
        self.assertTrue(cleaned["category_training_eligible"].all())
        self.assertEqual(report["label_conflicts"]["category"]["validation_groups"], 1)
        self.assertEqual(cleaned[CATEGORY].tolist(), ["Performance", "Technical"])

    def test_near_duplicate_links_are_transitive(self):
        texts = [
            "abcdefghijklmnopqrstuvwxy",
            "abcdefghijklmnopqrstu1234",
            "abcdefghijklmnopq12345678",
        ]
        groups, pairs = compare_templates(texts)
        self.assertEqual(sum(bool(pair["grouping_reason"]) for pair in pairs), 2)
        self.assertEqual(len(set(groups.values())), 1)


class GroupedValidationTest(unittest.TestCase):
    def test_outer_and_inner_folds_keep_mixed_label_group_together(self):
        labels = np.array(["A", "B"] * 6)
        groups = np.array(["shared", "shared", *[f"group{i}" for i in range(10)]])
        outer = grouped_folds(labels, groups, maximum_folds=4, seed=42)
        observed = []
        for train, test in outer:
            self.assertEqual(set(labels[test]), {"A", "B"})
            self.assertFalse(set(groups[train]) & set(groups[test]))
            observed.extend(test)
            for inner_train, inner_test in grouped_folds(labels[train], groups[train], 3, 42):
                self.assertFalse(set(groups[train][inner_train]) & set(groups[train][inner_test]))
                self.assertFalse(set(groups[test]) & set(groups[train][inner_test]))
        self.assertEqual(sorted(observed), list(range(len(labels))))

    def test_single_group_for_a_category_rejects_validation(self):
        labels = np.array(["A", "A", "B", "B"])
        groups = np.array(["linked", "linked", "first", "second"])
        with self.assertRaisesRegex(ValueError, "Too few distinct groups"):
            grouped_folds(labels, groups, 4, 42)


if __name__ == "__main__":
    unittest.main()
