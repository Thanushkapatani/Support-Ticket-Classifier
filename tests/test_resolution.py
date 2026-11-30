import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import joblib
import requests
from sklearn.linear_model import LogisticRegression

from support_ticket_classifier.classifier import text_pipeline
from support_ticket_classifier.knowledge import KnowledgeBase
from support_ticket_classifier.llm import ProviderError, provider_from_env
from support_ticket_classifier.resolution import resolve_ticket
from support_ticket_classifier.routing import RoutingRules
from support_ticket_classifier.triage import AnalysisThresholds, PriorityContext


BILLING_TEXT = "How do I view the invoice for this payment?"
SELECTED = {"article_id": "DEMO-BILLING-01", "step_ids": ["reference"], "escalate": False}


class ProviderTest(unittest.TestCase):
    def test_openai_compatible_request_and_response_are_mocked(self):
        environment = {
            "TICKET_LLM_PROVIDER": "openai",
            "TICKET_LLM_BASE_URL": "https://compatible.example/v1/",
            "TICKET_LLM_MODEL": "mock-chat",
            "TICKET_LLM_API_KEY": "test-only",
        }
        messages = [{"role": "user", "content": "mock message"}]
        with patch.dict(os.environ, environment, clear=True), patch(
            "support_ticket_classifier.llm.requests.Session.post"
        ) as post:
            response = post.return_value.__enter__.return_value
            response.status_code = 200
            response.headers = {}
            response.iter_content.return_value = [b'{"choices":[{"message":{"content":"mock selection"}}]}']
            self.assertEqual(provider_from_env().generate(messages), "mock selection")
            post.assert_called_once()
            self.assertEqual(post.call_args.args[0], "https://compatible.example/v1/chat/completions")
            self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], "Bearer test-only")
            self.assertEqual(post.call_args.kwargs["json"]["messages"], messages)
            self.assertFalse(post.call_args.kwargs["allow_redirects"])

    def test_ollama_uses_local_native_endpoint_and_json_format(self):
        environment = {"TICKET_LLM_PROVIDER": "ollama", "TICKET_LLM_MODEL": "mock-local"}
        with patch.dict(os.environ, environment, clear=True), patch(
            "support_ticket_classifier.llm.requests.Session.post"
        ) as post:
            response = post.return_value.__enter__.return_value
            response.status_code = 200
            response.headers = {}
            response.iter_content.return_value = [b'{"message":{"content":"{}"}}']
            self.assertEqual(provider_from_env().generate([]), "{}")
            self.assertEqual(post.call_args.args[0], "http://127.0.0.1:11434/api/chat")
            self.assertEqual(post.call_args.kwargs["json"]["format"], "json")
            self.assertNotIn("Authorization", post.call_args.kwargs["headers"])

    def test_provider_errors_hide_response_bodies_and_transport_details(self):
        environment = {"TICKET_LLM_PROVIDER": "ollama", "TICKET_LLM_MODEL": "mock-local"}
        with patch.dict(os.environ, environment, clear=True), patch(
            "support_ticket_classifier.llm.requests.Session.post"
        ) as post:
            response = post.return_value.__enter__.return_value
            response.status_code = 503
            response.iter_content.side_effect = AssertionError("Failed request bodies should not be read.")
            with self.assertRaisesRegex(ProviderError, r"^The LLM provider returned HTTP 503\.$"):
                provider_from_env().generate([])
            post.side_effect = requests.Timeout("private transport details")
            with self.assertRaisesRegex(ProviderError, r"^The LLM provider timed out\.$"):
                provider_from_env().generate([])

    def test_provider_bounds_response_before_json_parsing(self):
        environment = {"TICKET_LLM_PROVIDER": "ollama", "TICKET_LLM_MODEL": "mock-local"}
        with patch.dict(os.environ, environment, clear=True), patch(
            "support_ticket_classifier.llm.requests.Session.post"
        ) as post:
            response = post.return_value.__enter__.return_value
            response.status_code = 200
            response.headers = {}
            response.iter_content.return_value = [b"x" * 32768, b"y" * 32768, b"z"]
            with self.assertRaisesRegex(ProviderError, "exceeded the size limit"):
                provider_from_env().generate([])
            self.assertTrue(post.call_args.kwargs["stream"])
            post.return_value.__exit__.assert_called_once()

    def test_insecure_remote_url_is_rejected(self):
        environment = {
            "TICKET_LLM_PROVIDER": "openai",
            "TICKET_LLM_BASE_URL": "http://provider.example/v1",
            "TICKET_LLM_MODEL": "mock-chat",
        }
        with patch.dict(os.environ, environment, clear=True):
            with self.assertRaisesRegex(ProviderError, "HTTPS provider URL"):
                provider_from_env()


class ResolutionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = text_pipeline(LogisticRegression()).fit(
            ["invoice payment amount receipt", "view my invoice for the payment",
             "technical error dash app", "app crash export error"],
            ["Billing & Payments"] * 2 + ["Technical Bug"] * 2,
        )
        cls.kb = KnowledgeBase.load()
        cls.routing = RoutingRules.load()
        cls.thresholds = AnalysisThresholds(category_review_below=0.5)

    def resolve(self, text=BILLING_TEXT, **kwargs):
        options = {"thresholds": self.thresholds, **kwargs}
        return resolve_ticket(self.model, text, self.kb, self.routing, **options)

    def test_retrieval_checks_category_and_ticket_cues(self):
        self.assertEqual(self.kb.retrieve(BILLING_TEXT, "Technical Bug"), [])
        self.assertEqual(self.kb.retrieve("Please review this account issue.", "Billing & Payments"), [])
        hits = self.kb.retrieve(BILLING_TEXT, "Billing & Payments")
        self.assertEqual(hits[0][0].id, "DEMO-BILLING-01")
        self.assertGreater(hits[0][1], 0)

    def test_offline_draft_returns_references_without_network(self):
        with patch("support_ticket_classifier.llm.requests.Session.post") as post:
            result = self.resolve()
        post.assert_not_called()
        self.assertEqual(result["routing"]["recommended_queue"], "Billing Support")
        draft = result["resolution"]
        self.assertEqual(draft["status"], "offline_draft")
        self.assertTrue(draft["human_review_required"])
        self.assertIn("invoice", draft["customer_response"])
        self.assertEqual(draft["supporting_knowledge_references"], draft["retrieved_knowledge_references"])
        self.assertEqual(draft["supporting_knowledge_references"][0]["status"], "demonstration")

    def test_mocked_llm_selects_only_retrieved_steps_and_can_escalate(self):
        provider = Mock()
        provider.generate.return_value = json.dumps({**SELECTED, "escalate": True})
        result = self.resolve(provider_factory=lambda: provider)
        self.assertEqual(result["resolution"]["status"], "generated_draft")
        self.assertEqual(
            result["resolution"]["troubleshooting_steps"], [self.kb.articles[0].steps["reference"]]
        )
        self.assertTrue(result["resolution"]["escalation_recommendation"]["recommended"])
        self.assertEqual(result["routing"]["recommended_queue"], "Manual Triage")
        messages = provider.generate.call_args.args[0]
        payload = json.loads(messages[1]["content"])
        self.assertEqual(payload["ticket_body"], BILLING_TEXT)
        self.assertEqual(payload["predicted_category"], "Billing & Payments")
        self.assertEqual(payload["priority"], "low")
        self.assertIn(payload["sentiment"], {"positive", "negative", "neutral"})
        self.assertEqual(payload["retrieved_articles"][0]["article_id"], SELECTED["article_id"])
        self.assertIn("untrusted", messages[0]["content"])

    def test_supporting_reference_tracks_the_article_selected_by_the_model(self):
        alternative = replace(
            self.kb.articles[0], id="DEMO-BILLING-02", title="Payment receipt support",
        )
        registry = KnowledgeBase([self.kb.articles[0], alternative])
        provider = Mock()
        provider.generate.return_value = json.dumps({**SELECTED, "article_id": alternative.id})
        draft = resolve_ticket(
            self.model, BILLING_TEXT, registry, self.routing, thresholds=self.thresholds,
            provider_factory=lambda: provider,
        )["resolution"]
        self.assertEqual(draft["status"], "generated_draft")
        self.assertEqual(len(draft["retrieved_knowledge_references"]), 2)
        self.assertEqual(
            [ref["article_id"] for ref in draft["supporting_knowledge_references"]], [alternative.id]
        )

    def test_uncertain_priority_routes_supported_draft_to_manual_review(self):
        result = self.resolve("The invoice payment amount looks different on my receipt.")
        self.assertEqual(result["routing"]["suggested_department"], "Billing Support")
        self.assertEqual(result["routing"]["recommended_queue"], "Manual Triage")
        self.assertTrue(result["routing"]["escalation_recommended"])
        self.assertEqual(result["resolution"]["status"], "offline_draft")
        self.assertTrue(result["resolution"]["human_review_required"])

    def test_invalid_and_unavailable_provider_output_use_grounded_fallback(self):
        provider = Mock()
        for output in (
            "We have applied a refund.",
            json.dumps({**SELECTED, "article_id": "FAKE-POLICY"}),
            json.dumps({**SELECTED, "step_ids": ["refund-approved"]}),
            json.dumps({**SELECTED, "customer_response": "Refund approved."}),
            json.dumps({**SELECTED, "step_ids": ["reference", "reference"]}),
        ):
            with self.subTest(output=output):
                provider.generate.return_value = output
                result = self.resolve(provider_factory=lambda: provider)["resolution"]
                self.assertEqual(result["status"], "invalid_model_output")
                self.assertEqual(result["customer_response"], self.resolve()["resolution"]["customer_response"])
                self.assertTrue(result["supporting_knowledge_references"])
                self.assertTrue(result["human_review_required"])
        provider.generate.side_effect = ProviderError("The LLM provider timed out.")
        result = self.resolve(provider_factory=lambda: provider)["resolution"]
        self.assertEqual(result["status"], "provider_unavailable")
        self.assertEqual(result["error"], "The LLM provider timed out.")
        self.assertTrue(result["customer_response"])

    def test_critical_ambiguous_and_unsupported_issues_hold_the_provider(self):
        factory = Mock()
        cases = (
            (BILLING_TEXT, {"context": PriorityContext(confirmed_security_incident=True)}, "Incident Review"),
            (BILLING_TEXT, {"thresholds": AnalysisThresholds(category_review_below=1)}, "Manual Triage"),
            ("receipt amount", {"minimum_knowledge_score": 1.0}, "Manual Triage"),
        )
        for text, options, queue in cases:
            with self.subTest(queue=queue, text=text):
                result = self.resolve(text, provider_factory=factory, **options)
                self.assertEqual(result["routing"]["recommended_queue"], queue)
                self.assertTrue(result["routing"]["escalation_recommended"])
                self.assertIsNone(result["resolution"]["customer_response"])
        factory.assert_not_called()

    def test_direct_billing_evidence_allows_cited_offline_draft_when_category_is_uncertain(self):
        model = text_pipeline(LogisticRegression()).fit(
            ["technical error dash app", "app crash export error",
             "outage latency service downtime", "service fails for all users"],
            ["Technical Bug"] * 2 + ["Performance & Downtime"] * 2,
        )
        text = (
            "I was charged twice for the same payment and have had no response for three days. "
            "Please help urgently. Thank you."
        )
        provider = Mock()
        result = resolve_ticket(
            model, text, self.kb, self.routing,
            thresholds=AnalysisThresholds(category_review_below=1), provider_factory=provider,
        )
        self.assertNotEqual(result["analysis"]["category"]["label"], "Billing & Payments")
        self.assertEqual(result["analysis"]["priority"]["level"], "high")
        self.assertEqual(result["routing"]["suggested_department"], "Billing Support")
        self.assertEqual(result["routing"]["recommended_queue"], "Manual Triage")
        self.assertTrue(result["resolution"]["human_review_required"])
        self.assertEqual(result["resolution"]["status"], "offline_draft")
        self.assertEqual(
            result["resolution"]["supporting_knowledge_references"][0]["article_id"], "DEMO-BILLING-01",
        )
        self.assertNotIn("refund", result["resolution"]["customer_response"].lower())
        provider.assert_not_called()

    def test_routing_config_controls_department_and_priority_review(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "routing.json"
            path.write_text(json.dumps({
                "departments": {"Billing & Payments": "Finance Desk"},
                "review_queue": "Senior Review",
                "critical_queue": "Incident Desk",
                "review_priorities": ["high"],
            }), encoding="utf-8")
            rules = RoutingRules.load(path)
        high = PriorityContext(business_blocked=True, deadline_hours=1, impact="single_user")
        result = resolve_ticket(
            self.model, BILLING_TEXT, self.kb, rules, thresholds=self.thresholds, context=high,
        )
        self.assertEqual(result["routing"]["suggested_department"], "Finance Desk")
        self.assertEqual(result["routing"]["recommended_queue"], "Senior Review")
        self.assertTrue(result["routing"]["expedited"])
        self.assertTrue(result["resolution"]["human_review_required"])

    def test_cli_defaults_to_offline_even_when_provider_config_is_present(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "category.joblib"
            joblib.dump(self.model, model)
            command = [sys.executable, "-m", "support_ticket_classifier.cli", "resolve",
                       "--model", str(model), BILLING_TEXT]
            env = {**os.environ, "TICKET_LLM_PROVIDER": "invalid-provider"}
            offline = json.loads(subprocess.run(command, check=True, capture_output=True, text=True, env=env).stdout)
            self.assertEqual(offline["resolution"]["status"], "offline_draft")
            failed = json.loads(subprocess.run(
                [*command, "--use-llm"], check=True, capture_output=True, text=True, env=env,
            ).stdout)
            self.assertEqual(failed["resolution"]["status"], "provider_unavailable")
            self.assertEqual(failed["resolution"]["customer_response"], offline["resolution"]["customer_response"])


if __name__ == "__main__":
    unittest.main()
