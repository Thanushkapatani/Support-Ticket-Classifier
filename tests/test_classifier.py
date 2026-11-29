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


class TicketClassifierTest(unittest.TestCase):
    def test_clean_text(self):
        self.assertEqual(
            clean_text(" &lt;p&gt;Reset\tMY password&lt;/p&gt; https://example.com/reset "),
            "reset my password",
        )

    def test_csv_explore_and_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            csv = Path(directory) / "tickets.csv"
            csv.write_text("text,category\nInvoice is overdue,billing\nReset password,access\n",
                           encoding="utf-8")
            result = explore(load_tickets(csv))
            self.assertEqual(result["tickets"], 2)
            self.assertEqual(result["categories"], {"access": 1, "billing": 1})
            self.assertEqual(result["words_per_ticket"], {"min": 2, "median": 2.5, "max": 3})
            for contents, message in [
                ("text\nTest ticket\n", "Missing CSV columns: category"),
                ("text,category\nhttps://example.com,billing\n", "category: 1"),
                ("text,category\nHello, misplaced comma,billing\n", "records must match the header"),
            ]:
                with self.subTest(contents=contents):
                    csv.write_text(contents, encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, message):
                        load_tickets(csv)

    def test_csv_holdout_preserves_a_rare_category(self):
        tickets = pd.DataFrame({
            "text": ["Invoice overdue"] * 19 + ["Duplicate transaction", "Forgot password", "Reset password"],
            "category": ["billing"] * 20 + ["access"] * 2,
        })
        model, report = train_and_evaluate(tickets)
        self.assertEqual(report["per_category"]["access"]["support"], 1)
        self.assertEqual(predict(model, "Reset password"), "access")
        self.assertEqual(report["source_rows"], 22)
        self.assertEqual(report["training_tickets"] + report["holdout_tickets"], 4)
        with self.assertRaisesRegex(ValueError, "Too few distinct groups"):
            train_and_evaluate(tickets.iloc[:-1])
        with self.assertRaisesRegex(ValueError, "at least one word"):
            predict(model, "<br> https://example.com")


    def test_csv_rejects_conflicting_normalized_labels(self):
        tickets = pd.DataFrame({
            "text": ["Invoice 12 is overdue", "Invoice 34 is overdue"],
            "category": ["billing", "access"],
        })
        with self.assertRaisesRegex(ValueError, "conflicting category labels"):
            train_and_evaluate(tickets)


if __name__ == "__main__":
    unittest.main()
