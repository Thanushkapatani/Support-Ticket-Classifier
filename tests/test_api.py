import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
from fastapi.testclient import TestClient
from openpyxl import Workbook
from sklearn.linear_model import LogisticRegression

from support_ticket_classifier.api import ApiSettings, create_app
from support_ticket_classifier.classifier import text_pipeline
from support_ticket_classifier.uploads import MAX_UPLOAD_BYTES

METRICS = Path(__file__).resolve().parents[1] / "docs" / "optimization"
BILLING = "How do I view the invoice for this payment?"


class ApiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.model_path = Path(directory.name) / "category.joblib"
        model = text_pipeline(LogisticRegression()).fit(
            ["invoice payment amount receipt", "view my invoice for the payment",
             "technical error dash app", "app crash export error"],
            ["Billing & Payments"] * 2 + ["Technical Bug"] * 2,
        )
        joblib.dump(model, cls.model_path)

    def app(self, **overrides):
        return create_app(ApiSettings(**{
            "model_path": self.model_path, "metrics_dir": METRICS, "allowed_hosts": ("testserver",), **overrides,
        }))

    def test_load_once_metadata_and_swagger(self):
        app = self.app()
        with patch("support_ticket_classifier.api.joblib.load", wraps=joblib.load) as load:
            with TestClient(app) as client:
                health = client.get("/health")
                self.assertEqual(health.json()["status"], "ready")
                self.assertFalse(health.json()["llm_enabled"])
                categories = client.get("/categories").json()["categories"]
                self.assertEqual(categories[0], {"label": "Billing & Payments", "department": "Billing Support"})
                for _ in range(2):
                    response = client.post("/analyze", json={"text": BILLING})
                    self.assertEqual(response.status_code, 200, response.text)
                    result = response.json()
                    self.assertEqual(result["analysis"]["category"]["label"], "Billing & Payments")
                    self.assertEqual(result["routing"]["recommended_queue"], "Billing Support")
                    self.assertNotIn("uncalibrated_model_probability", response.text)
                    self.assertNotIn('"confidence"', response.text)
                source = json.loads((METRICS / "model-comparison.json").read_text())
                metrics = client.get("/model-metrics").json()
                self.assertEqual(metrics["models"]["Logistic Regression"], source["models"]["Logistic Regression"])
                self.assertEqual(metrics["evaluated_templates"], source["evaluated_templates"])
                self.assertIn("Swagger UI", client.get("/docs").text)
                self.assertEqual(
                    set(client.get("/openapi.json").json()["paths"]),
                    {"/health", "/analyze", "/resolve", "/batch-analyze", "/model-metrics", "/categories"},
                )
            load.assert_called_once_with(self.model_path)

    def test_local_api_rejects_unconfigured_hosts(self):
        with TestClient(self.app(allowed_hosts=("127.0.0.1",))) as client:
            self.assertEqual(client.get("/health").status_code, 400)
            self.assertEqual(client.get("http://127.0.0.1/health").status_code, 200)

    def test_missing_artifact_keeps_health_and_metrics_accessible(self):
        with TestClient(self.app(model_path=self.model_path.with_suffix(".absent"))) as client:
            self.assertEqual(client.get("/health").status_code, 503)
            self.assertTrue(client.get("/health").json()["metrics_available"])
            self.assertEqual(client.get("/model-metrics").status_code, 200)
            self.assertEqual(client.post("/analyze", json={"text": BILLING}).status_code, 503)

    def test_inconsistent_benchmark_is_unavailable_without_breaking_inference(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            comparison = json.loads((METRICS / "model-comparison.json").read_text(encoding="utf-8"))
            comparison["models"][comparison["selected_model"]]["confusion_matrix"] = [[1]]
            (directory / "model-comparison.json").write_text(json.dumps(comparison), encoding="utf-8")
            (directory / "quality-audit.json").write_bytes((METRICS / "quality-audit.json").read_bytes())
            with TestClient(self.app(metrics_dir=directory)) as client:
                self.assertFalse(client.get("/health").json()["metrics_available"])
                self.assertEqual(client.get("/model-metrics").status_code, 503)
                self.assertEqual(client.post("/analyze", json={"text": BILLING}).status_code, 200)

    def test_resolve_is_offline_by_default_and_requires_server_opt_in(self):
        with patch("support_ticket_classifier.llm.requests.Session.post") as post, TestClient(self.app()) as client:
            response = client.post("/resolve", json={"text": BILLING})
            self.assertEqual(response.status_code, 200)
            draft = response.json()["resolution"]
            self.assertEqual(draft["status"], "offline_draft")
            self.assertTrue(draft["human_review_required"])
            self.assertEqual(draft["supporting_knowledge_references"][0]["article_id"], "DEMO-BILLING-01")
            self.assertEqual(client.post("/resolve", json={"text": BILLING, "use_llm": True}).status_code, 403)
            post.assert_not_called()

    def test_enabled_provider_uses_a_structured_mock(self):
        with patch("support_ticket_classifier.api.provider_from_env") as factory:
            factory.return_value.generate.return_value = json.dumps({
                "article_id": "DEMO-BILLING-01", "step_ids": ["reference"], "escalate": False,
            })
            with TestClient(self.app(llm_enabled=True)) as client:
                response = client.post("/resolve", json={"text": BILLING, "use_llm": True})
                self.assertEqual(response.json()["resolution"]["status"], "generated_draft")
                critical = client.post("/resolve", json={
                    "text": BILLING, "use_llm": True, "context": {"confirmed_security_incident": True},
                })
                self.assertEqual(critical.json()["routing"]["recommended_queue"], "Incident Review")
            factory.assert_called_once()

    def test_validation_and_both_request_size_guards(self):
        with TestClient(self.app()) as client:
            rejected = client.post("/analyze", json={"text": "CLIENT TICKET", "context": {"impact": "invalid"}})
            self.assertEqual(rejected.status_code, 422)
            self.assertNotIn("CLIENT TICKET", rejected.text)
            self.assertEqual(client.post("/analyze", json={"text": " "}).status_code, 422)
            self.assertEqual(client.post("/analyze", json={"text": "x" * 8001}).status_code, 422)
            self.assertEqual(client.post("/analyze", content=b"x" * (130 * 1024)).status_code, 413)
            def chunks():
                yield b"x" * 65536
                yield b"x" * 65536
                yield b"x"
            self.assertEqual(client.post("/analyze", content=chunks()).status_code, 413)

    def test_csv_and_xlsx_report_row_errors_without_echoing_ticket_text(self):
        with TestClient(self.app()) as client:
            csv = f"ticket_id,text\nT-1,{BILLING}\nT-2,\n".encode()
            response = client.post("/batch-analyze", files={"file": ("batch.csv", csv, "text/csv")})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertNotIn(BILLING, response.text)
            batch = response.json()
            self.assertEqual((batch["total"], batch["succeeded"], batch["failed"]), (2, 1, 1))
            self.assertEqual(batch["rows"][0]["ticket_id"], "T-1")

            book = Workbook()
            book.active.append(["Ticket Body", "Ticket ID"])
            book.active.append([BILLING, "T-1"])
            book.active.append(["=1+2", "T-2"])
            workbook = io.BytesIO()
            book.save(workbook)
            excel = client.post("/batch-analyze", files={"file": ("tickets.xlsx", workbook.getvalue())})
            self.assertEqual(excel.status_code, 200, excel.text)
            self.assertEqual(excel.json()["failed"], 1)

    def test_upload_errors_for_row_limit_size_and_unsupported_format(self):
        with TestClient(self.app()) as client:
            for name, data, code in [
                ("x.txt", b"text\ninquiry", 415),
                ("x.csv", b"unknown\ninquiry", 422),
                ("x.xlsx", b"invalid workbook", 422),
                ("x.csv", b"text\n" + b"row\n" * 501, 413),
                ("x.csv", b"text\n" + b"x" * MAX_UPLOAD_BYTES, 413),
            ]:
                with self.subTest(name=name, code=code):
                    result = client.post("/batch-analyze", files={"file": (name, data)})
                    self.assertEqual(result.status_code, code, result.text)


if __name__ == "__main__":
    unittest.main()
