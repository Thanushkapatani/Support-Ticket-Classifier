import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from support_ticket_classifier.classifier import text_pipeline
from support_ticket_classifier.triage import (
    AnalysisThresholds,
    PriorityContext,
    analyze_ticket,
    assess_priority,
    assess_sentiment,
    assess_vader,
)
from support_ticket_classifier.triage_evaluation import audit_triage, evaluate_reviewed_priority
from support_ticket_classifier.workbook import BODY, CATEGORY


class PriorityTest(unittest.TestCase):
    def test_four_urgency_levels_include_readable_explanations(self):
        cases = [
            ("How do I download an invoice? No rush.", PriorityContext(), "low"),
            ("Unable to deploy the latest update.", PriorityContext(), "medium"),
            ("The service is offline.", PriorityContext(impact="single_user"), "high"),
            ("The platform is completely down. None of our agents can access it.",
             PriorityContext(), "critical"),
        ]
        for text, context, expected in cases:
            with self.subTest(expected=expected):
                result = assess_priority(text, context)
                self.assertEqual(result["level"], expected)
                self.assertTrue(result["explanation"])
                self.assertTrue(result["indicators"])
                self.assertEqual(result["score"], sum(item["points"] for item in result["indicators"]))

    def test_urgency_alone_and_qualified_outage_request_review_without_escalation(self):
        for text in (
            "This is urgent!",
            "The service is not down for all users.",
            "The service is down for scheduled maintenance.",
            "The production outage is resolved.",
        ):
            with self.subTest(text=text):
                result = assess_priority(text)
                self.assertEqual(result["level"], "medium")
                self.assertTrue(result["review_reasons"])

    def test_general_user_mention_does_not_establish_widespread_impact(self):
        result = assess_priority("The service is down. All users can still log in.")
        self.assertEqual(result["level"], "high")
        self.assertTrue(result["review_reasons"])

    def test_duplicate_payment_with_elapsed_nonresponse_is_high_but_not_critical(self):
        text = "Three days with no response after I paid twice. Please help urgently. Thank you."
        result = assess_priority(text)
        self.assertEqual(result["level"], "high")
        self.assertEqual(
            {item["indicator"] for item in result["indicators"]},
            {"duplicate_payment", "prolonged_response_delay", "urgency_language"},
        )
        requesting_fix = assess_priority(
            "I was charged twice and have had no response for three days. Please get this resolved urgently."
        )
        self.assertEqual(requesting_fix["level"], "high")
        for sample in (
            "This is urgent!",
            "I was billed twice.",
            "I am still waiting for a response after three days.",
            "What happens if my card is charged twice?",
            "I was charged twice, but you reversed the duplicate charge. Thank you!",
        ):
            with self.subTest(sample=sample):
                self.assertNotIn(assess_priority(sample)["level"], {"high", "critical"})

    def test_intake_context_and_custom_cutoffs(self):
        text = "The platform is down for all customers."
        conflicting = assess_priority(text, PriorityContext(impact="single_user"))
        self.assertEqual(conflicting["level"], "high")
        self.assertTrue(conflicting["review_reasons"])
        self.assertEqual(assess_priority("Please check.", PriorityContext(
            confirmed_security_incident=True,
        ))["level"], "critical")
        context = PriorityContext(business_blocked=True, deadline_hours=3)
        self.assertEqual(assess_priority("Please check.", context)["level"], "high")
        thresholds = AnalysisThresholds(urgent_deadline_hours=2)
        self.assertEqual(assess_priority("Please check.", context, thresholds)["level"], "medium")

    def test_inconsistent_or_nonfinite_configuration_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            AnalysisThresholds(priority_high=7)
        with self.assertRaisesRegex(ValueError, "straddle zero"):
            AnalysisThresholds(sentiment_negative=0)
        with self.assertRaisesRegex(ValueError, "finite"):
            PriorityContext(deadline_hours=float("inf"))


class SentimentTest(unittest.TestCase):
    def test_vader_produces_three_labels_and_bounded_scores(self):
        for text, expected in (
            ("I love this service! Thank you!", "positive"),
            ("The report contains three rows.", "neutral"),
            ("This is awful and frustrating.", "negative"),
        ):
            with self.subTest(expected=expected):
                result = assess_sentiment(text)
                self.assertEqual(result["label"], expected)
                self.assertGreaterEqual(result["scores"]["compound"], -1)
                self.assertLessEqual(result["scores"]["compound"], 1)
                self.assertAlmostEqual(sum(result["scores"][key] for key in ("negative", "neutral", "positive")),
                                       1, places=2)

    def test_courtesy_does_not_turn_an_unresolved_billing_complaint_positive(self):
        text = (
            "I was charged twice for the same payment and have had no response for three days. "
            "Please help urgently. Thank you."
        )
        baseline = assess_vader(text)
        improved = assess_sentiment(text)
        self.assertEqual(baseline["label"], "positive")
        self.assertEqual(improved["label"], "negative")
        self.assertEqual(improved["scores"], baseline["scores"])
        self.assertEqual(
            assess_sentiment("You reversed the duplicate charge. Everything now looks correct. Thank you!")["label"],
            "positive",
        )

    def test_unavailable_optional_model_explains_offline_fallback(self):
        with patch("support_ticket_classifier.triage.configured_sentiment", return_value=(None, True)):
            result = assess_sentiment("I still have no response after three days. Thank you.")
        self.assertEqual(result["label"], "negative")
        self.assertEqual(result["method"], "vader_support")
        self.assertTrue(any("transformer was unavailable" in reason for reason in result["review_reasons"]))

    def test_thresholds_and_mixed_language_can_request_review(self):
        thresholds = AnalysisThresholds(sentiment_positive=0.45, sentiment_review_margin=0.02)
        adjusted = assess_sentiment("Good.", thresholds)
        self.assertEqual(adjusted["label"], "neutral")
        self.assertTrue(adjusted["review_reasons"])
        self.assertTrue(assess_sentiment("Great service and terrible support.")["review_reasons"])
        emphatic = assess_sentiment("<b>This is awful!!!</b> https://example.com/love")
        self.assertLess(emphatic["scores"]["compound"], assess_sentiment("This is awful.")["scores"]["compound"])


class UnifiedAnalysisTest(unittest.TestCase):
    @staticmethod
    def _model(estimator):
        return text_pipeline(estimator).fit(
            ["Invoice amount is incorrect", "My payment was declined", "Service is down",
             "Production platform is unavailable"],
            ["Billing", "Billing", "Downtime", "Downtime"],
        )

    def test_raw_probability_is_separate_from_confidence_and_review_is_configurable(self):
        model = self._model(LogisticRegression())
        thresholds = AnalysisThresholds(category_review_below=1.0)
        analyzed = analyze_ticket(model, "The service is down.", thresholds=thresholds)
        self.assertEqual(analyzed["category"]["label"], "Downtime")
        self.assertIsNone(analyzed["category"]["confidence"])
        self.assertIsInstance(analyzed["category"]["uncalibrated_model_probability"], float)
        self.assertTrue(analyzed["human_review"]["recommended"])
        self.assertTrue(analyzed["human_review"]["reasons"]["category"])
        result = analyze_ticket(model, "zqxv qzxv")
        self.assertIsNone(result["category"]["uncalibrated_model_probability"])
        self.assertIn("no features", result["human_review"]["reasons"]["category"][0])

    def test_models_without_probabilities_and_empty_ticket(self):
        model = self._model(LinearSVC())
        result = analyze_ticket(model, "Service is down.")
        self.assertIsNone(result["category"]["uncalibrated_model_probability"])
        self.assertTrue(result["human_review"]["reasons"]["category"])
        with self.assertRaisesRegex(ValueError, "at least one word"):
            analyze_ticket(model, "<br> https://example.com")

    def test_cli_returns_json_with_context_threshold_override_and_explanations(self):
        with tempfile.TemporaryDirectory() as directory:
            model, config = Path(directory) / "model.joblib", Path(directory) / "thresholds.json"
            joblib.dump(self._model(LogisticRegression()), model)
            config.write_text('{"category_review_below": 1.0}', encoding="utf-8")
            command = [sys.executable, "-m", "support_ticket_classifier.cli", "analyze",
                       "--model", str(model), "--config", str(config), "--impact", "widespread",
                       "The service is down."]
            execution = subprocess.run(command, check=True, capture_output=True, text=True)
            report = json.loads(execution.stdout)
            self.assertEqual(report["priority"]["level"], "critical")
            self.assertEqual(report["thresholds"]["category_review_below"], 1.0)
            self.assertTrue(all(report[key]["explanation"] for key in ("category", "priority", "sentiment")))
            config.write_text('{"unknown_option": 1}', encoding="utf-8")
            invalid = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(invalid.returncode, 2)
            self.assertIn("Invalid threshold config", invalid.stderr)


class TriageEvaluationTest(unittest.TestCase):
    def test_workbook_conflicts_are_audited_without_accuracy(self):
        tickets = pd.DataFrame({
            BODY: ["Payment 123 failed", "Payment 123 failed", "Payment 456 failed"],
            CATEGORY: ["Billing"] * 3,
            "Priority": ["High", "Low", "Low"],
            "Sentiment": ["Urgent", "Neutral", "Frustrated"],
        })
        report = audit_triage(tickets, AnalysisThresholds())
        self.assertEqual(report["historical_labels"]["Priority"]["exact_body_label_conflicts"]["rows"], 2)
        self.assertEqual(report["priority_label_agreement_upper_bound"]["identical_raw_body"]["maximum_agreeing_rows"], 2)
        self.assertFalse(report["independent_evaluation"]["performed"])
        self.assertNotIn("accuracy", report)

    def test_priority_evaluator_excludes_unreviewed_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "reviewed.csv"
            path.write_text(
                "text,priority,reviewed,impact\n"
                "The system is down,Critical,true,widespread\n"
                "General question,low,true,\n"
                "Unable to access system,high,false,\n",
                encoding="utf-8",
            )
            result = evaluate_reviewed_priority(path, AnalysisThresholds())
            self.assertEqual(result["reviewed_records"], 2)
            self.assertEqual(result["excluded_unreviewed_records"], 1)
            self.assertEqual(result["confusion_matrix"][3][3], 1)
            self.assertEqual(result["per_priority"]["medium"]["support"], 0)
            path.write_text("text,priority,reviewed\nTest message,high,false\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "at least one explicitly reviewed"):
                evaluate_reviewed_priority(path, AnalysisThresholds())


if __name__ == "__main__":
    unittest.main()
