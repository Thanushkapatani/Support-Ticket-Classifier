import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from support_ticket_classifier.classifier import (
    clean_text,
    explore,
    load_tickets,
    predict,
    train_and_evaluate,
)

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample_tickets.csv"


class TicketClassifierTest(unittest.TestCase):
    def test_clean_text(self):
        self.assertEqual(
            clean_text(" &lt;p&gt;Reset\tMY password&lt;/p&gt; https://example.com/reset "),
            "reset my password",
        )

    def test_explore_sample(self):
        result = explore(load_tickets(SAMPLE))
        self.assertEqual(result["tickets"], 75)
        self.assertEqual(result["categories"]["technical"], 15)
        lengths = result["words_per_ticket"]
        self.assertLess(lengths["min"], lengths["median"])
        self.assertLess(lengths["median"], lengths["max"])

    def test_load_rejects_invalid_records_and_missing_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            csv = Path(directory) / "tickets.csv"
            csv.write_text("text\nTest ticket\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Missing CSV columns: category"):
                load_tickets(csv)
            csv.write_text("text,category\nhttps://example.com,billing\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "category: 1"):
                load_tickets(csv)
            csv.write_text("text,category\nHello, misplaced comma,billing\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "records must match the header"):
                load_tickets(csv)

    def test_evaluation_is_reproducible_and_refits_on_all_categories(self):
        tickets = load_tickets(SAMPLE)
        model, report = train_and_evaluate(tickets)
        _, second_report = train_and_evaluate(tickets)
        self.assertEqual(report, second_report)
        self.assertEqual(report["training_tickets"] + report["holdout_tickets"], len(tickets))
        self.assertEqual(
            sum(metrics["support"] for metrics in report["per_category"].values()),
            report["holdout_tickets"],
        )
        self.assertGreater(report["accuracy"], report["baseline_accuracy"])
        self.assertEqual(set(model.classes_), set(tickets["category"]))
        with self.assertRaisesRegex(ValueError, "at least one word"):
            predict(model, "<br> https://example.com")

    def test_small_and_imbalanced_categories_are_in_both_partitions(self):
        tickets = pd.DataFrame({
            "text": ["Invoice overdue"] * 20 + ["Forgot password", "Reset password"],
            "category": ["billing"] * 20 + ["access"] * 2,
        })
        model, report = train_and_evaluate(tickets)
        self.assertEqual(report["per_category"]["access"]["support"], 1)
        self.assertEqual(predict(model, "Reset password"), "access")
        with self.assertRaisesRegex(ValueError, "two tickets per category"):
            train_and_evaluate(tickets.iloc[:-1])

    def test_cli_saves_model_and_predicts_in_a_new_process(self):
        command = [sys.executable, "-m", "support_ticket_classifier.cli"]
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "tickets.joblib"
            trained = subprocess.run(
                [*command, "train", str(SAMPLE), "--model", str(model)],
                check=True, capture_output=True, text=True,
            )
            self.assertGreater(json.loads(trained.stdout)["macro_f1"], 0)
            predicted = subprocess.run(
                [*command, "predict", "--model", str(model),
                 "The parcel tracking says delivered but my package never arrived"],
                check=True, capture_output=True, text=True,
            )
            self.assertEqual(json.loads(predicted.stdout), {"category": "shipping"})


if __name__ == "__main__":
    unittest.main()
