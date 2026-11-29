import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from support_ticket_classifier.benchmark import benchmark_categories
from support_ticket_classifier.workbook import (
    BODY,
    CATEGORY,
    SHEET,
    audit_workbook,
    category_templates,
    normalize_template,
    read_workbook,
)


def workbook_rows():
    return pd.DataFrame({
        BODY: [
            "Invoice #111 is overdue on 10 Jan 2024.",
            "Invoice #222 is overdue on 12 Feb 2024.",
            "My payment receipt is missing.",
            "Login token was rejected.",
            "I cannot reset my account password.",
            "Login token was rejected.",
        ],
        CATEGORY: ["Billing"] * 3 + ["Technical"] * 3,
        "Priority": ["High", "Low", "High", "Low", "High", "High"],
        "Sentiment": ["Angry", "Neutral", "Neutral", "Neutral", "Angry", "Angry"],
        "Subcategory": ["Invoice"] * 3 + ["Login"] * 3,
        "Subject": ["[Invoice] example"] * 3 + ["[Login] example"] * 3,
        "AI Predicted Category": ["billing"] * 3 + ["technical"] * 3,
        "Resolution Note": [None, " ", "Resolved", "Resolved", None, None],
    })


class WorkbookTest(unittest.TestCase):
    def test_template_normalization_masks_variables(self):
        pairs = [
            ("I paid Rs.1,200 on 06 Mar 2024; send to help@example.com.",
             "I paid Rs.2,100 on 18 Feb 2024; send to admin@example.net."),
            ("Please remove Sarah Lee and transfer ownership.",
             "Please remove Arun Kumar and transfer ownership."),
            ("I need to downgrade from Pro to the Starter plan.",
             "I need to downgrade from Enterprise to the Basic plan."),
            ("Our Pro dashboard has not refreshed in 4 hours.",
             "Our Enterprise dashboard has not refreshed in 7 hours."),
        ]
        for first, second in pairs:
            with self.subTest(first=first):
                template = normalize_template(first)
                self.assertEqual(template, normalize_template(second))
                self.assertEqual(template, normalize_template(template))
        self.assertNotEqual(normalize_template("Invoice declined"), normalize_template("Login failed"))

    def test_use_named_sheet_and_audit_without_exporting_ticket_text(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tickets.xlsx"
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                pd.DataFrame({"count": [6]}).to_excel(writer, sheet_name="Dashboard", index=False)
                workbook_rows().to_excel(writer, sheet_name=SHEET, index=False)
            report = audit_workbook(read_workbook(path))

        self.assertEqual(report["rows"], 6)
        self.assertEqual(report["columns"]["Resolution Note"]["missing"], 4)
        self.assertEqual(report["distinct_exact_ticket_bodies"], 5)
        self.assertEqual(report["distinct_text_templates"], 4)
        self.assertEqual(report["leakage_checks"]["subject_prefix_matches_subcategory_rows"], 6)
        self.assertEqual(
            report["leakage_checks"]["AI Predicted Category"]["max_distinct_values_per_category"], 1
        )
        priority = report["labels"]["Priority"]
        self.assertEqual(priority["exact_body_label_conflicts"], {"groups": 1, "rows": 2})
        self.assertEqual(priority["template_label_conflicts"], {"groups": 2, "rows": 4})
        self.assertNotIn("Login token was rejected.", json.dumps(report))

    def test_benchmark_counts_each_template_once_and_excludes_label_proxies(self):
        tickets = workbook_rows()
        model, expected = benchmark_categories(tickets)
        duplicated = pd.concat([tickets, tickets.iloc[[0]]], ignore_index=True)
        _, actual = benchmark_categories(duplicated)
        self.assertEqual(actual["fold_sizes"], [2, 2])
        self.assertEqual(actual["templates_per_category"], {"Billing": 2, "Technical": 2})
        self.assertEqual(expected["models"], actual["models"])
        self.assertNotIn("resolved", model.named_steps["tfidf"].vocabulary_)
        self.assertNotIn("example", model.named_steps["tfidf"].vocabulary_)
        for scores in actual["models"].values():
            self.assertEqual(sum(map(sum, scores["confusion_matrix"])), 4)
            self.assertEqual(sum(row["support"] for row in scores["per_category"].values()), 4)

    def test_training_rejects_conflicting_or_too_few_category_templates(self):
        tickets = workbook_rows()
        tickets.loc[1, CATEGORY] = "Technical"
        with self.assertRaisesRegex(ValueError, "conflicting category labels"):
            category_templates(tickets)
        with self.assertRaisesRegex(ValueError, "two distinct templates"):
            benchmark_categories(workbook_rows().iloc[:-2])

    def test_cli_workbook_reports_and_persists_prediction_model(self):
        command = [sys.executable, "-m", "support_ticket_classifier.cli"]
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            path, model, reports = base / "tickets.xlsx", base / "tickets.joblib", base / "reports"
            tickets = workbook_rows()
            extra = tickets.iloc[[0, 0, 3, 3]].copy()
            extra[BODY] = [
                "The billed amount was charged twice.", "Please refund the invoice amount.",
                "Authentication failed after the update.", "My app settings are crashing.",
            ]
            pd.concat([tickets, extra]).to_excel(
                path, sheet_name=SHEET, index=False, engine="openpyxl"
            )
            source_bytes = path.read_bytes()
            for arguments in (
                ["explore", str(path), "--report-dir", str(reports)],
                ["quality", str(path), "--cleaned", str(base / "cleaned.csv"),
                 "--report-dir", str(reports)],
                ["train", str(path), "--model", str(model), "--report-dir", str(reports)],
            ):
                subprocess.run([*command, *arguments], check=True, capture_output=True, text=True)
            prediction = subprocess.run(
                [*command, "predict", "--model", str(model), "My invoice is overdue."],
                check=True, capture_output=True, text=True,
            )
            self.assertIn(json.loads(prediction.stdout)["category"], {"Billing", "Technical"})
            self.assertEqual(path.read_bytes(), source_bytes)
            self.assertEqual(len(pd.read_csv(base / "cleaned.csv")), len(tickets) + len(extra))
            audit = json.loads((reports / "dataset-audit.json").read_text())
            comparison = json.loads((reports / "model-comparison.json").read_text())
            quality = json.loads((reports / "quality-audit.json").read_text())
            self.assertEqual(audit["source"], comparison["source"])
            self.assertEqual(audit["source"], quality["source"])
            self.assertEqual(comparison["evaluated_templates"], 8)
            self.assertTrue((reports / "similarity-screen.png").is_file())
            for name in ("label-distributions", "data-quality", "model-comparison", "confusion-matrix"):
                self.assertGreater((reports / f"{name}.png").stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
