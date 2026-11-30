import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.parse import urlsplit

import joblib
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression
from streamlit.testing.v1 import AppTest

from support_ticket_classifier.api import ApiSettings, create_app
from support_ticket_classifier.classifier import text_pipeline
from support_ticket_classifier.dashboard import __file__ as dashboard_file
from support_ticket_classifier.dashboard_client import ApiClient, DashboardError, batch_records, safe_spreadsheet_value
from support_ticket_classifier.launcher import main as launch

BILLING = "How do I view the invoice for this payment?"


class DashboardIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        model_path = Path(directory.name) / "category.joblib"
        model = text_pipeline(LogisticRegression()).fit(
            ["invoice payment amount receipt", "view my invoice for the payment",
             "technical error dash app", "app crash export error"],
            ["Billing & Payments"] * 2 + ["Technical Bug"] * 2,
        )
        joblib.dump(model, model_path)
        cls.settings = ApiSettings(
            model_path=model_path, metrics_dir=Path(__file__).resolve().parents[1] / "docs" / "optimization",
            allowed_hosts=("testserver",),
        )

    @staticmethod
    def connect(backend):
        def relay(method, url, *, timeout, allow_redirects, **kwargs):
            return backend.request(method, urlsplit(url).path, follow_redirects=allow_redirects, **kwargs)
        return patch("support_ticket_classifier.dashboard_client.requests.Session.request", side_effect=relay)

    def test_pages_submit_to_real_fastapi_handlers_and_render_results(self):
        with TestClient(create_app(self.settings)) as backend, self.connect(backend):
            dashboard = AppTest.from_file(dashboard_file, default_timeout=20).run()
            self.assertFalse(dashboard.exception)
            self.assertEqual(dashboard.metric[0].label, "Workbook tickets")
            for page in ("Ticket Analyzer", "AI Resolution Assistant"):
                dashboard.sidebar.radio[0].set_value(page).run()
                dashboard.text_area[0].set_value(BILLING)
                dashboard.button[0].click().run()
                self.assertFalse(dashboard.exception)
                self.assertEqual(dashboard.metric[0].value, "Billing & Payments")
            self.assertIn("Offline", dashboard.info[0].value)
            dashboard.sidebar.radio[0].set_value("Analytics Dashboard").run()
            self.assertFalse(dashboard.exception)
            self.assertEqual(dashboard.metric[0].value, "2")
            dashboard.sidebar.radio[0].set_value("Model Performance").run()
            self.assertFalse(dashboard.exception)
            self.assertEqual(dashboard.metric[0].label, "Accuracy")
            self.assertEqual(dashboard.metric[0].value, "50.0%")
            dashboard.sidebar.radio[0].set_value("Bulk Ticket Analysis").run()
            self.assertFalse(dashboard.exception)
            dashboard.button[0].click().run()
            self.assertIn("Choose a ticket file", dashboard.error[0].value)

    def test_dashboard_client_uploads_real_multipart_and_exports_literal_ids(self):
        with TestClient(create_app(self.settings)) as backend, self.connect(backend):
            data = ApiClient().batch("demo.csv", f"ticket_id,text\n=1+2,{BILLING}\n".encode())
        exported = batch_records(data)[0]
        self.assertEqual(exported["category"], "Billing & Payments")
        self.assertEqual(safe_spreadsheet_value(exported["ticket_id"]), "'=1+2")
        self.assertEqual(safe_spreadsheet_value(-0.12), -0.12)


    def test_dashboard_client_rejects_non_object_http_payload(self):
        with patch("support_ticket_classifier.dashboard_client.requests.Session.request") as request:
            request.return_value.status_code = 200
            request.return_value.json.return_value = ["unexpected"]
            with self.assertRaisesRegex(DashboardError, "unreadable response"):
                ApiClient().health()
        self.assertEqual(safe_spreadsheet_value("\t123"), "'\t123")

    def test_launcher_keeps_provider_credentials_in_the_api_process(self):
        exited = Mock()
        exited.poll.return_value = 1
        exited.returncode = 1
        with patch.dict(os.environ, {"TICKET_LLM_API_KEY": "test-only", "TICKET_ENABLE_LLM": "true"}), patch(
            "support_ticket_classifier.launcher.subprocess.Popen", side_effect=[exited, exited],
        ) as processes:
            self.assertEqual(launch(["--model", str(self.settings.model_path)]), 1)
        backend, dashboard = [call.kwargs["env"] for call in processes.call_args_list]
        self.assertEqual(backend["TICKET_LLM_API_KEY"], "test-only")
        self.assertNotIn("TICKET_LLM_API_KEY", dashboard)
        self.assertNotIn("TICKET_ENABLE_LLM", dashboard)
        self.assertEqual(backend["TICKET_API_URL"], dashboard["TICKET_API_URL"])


if __name__ == "__main__":
    unittest.main()
